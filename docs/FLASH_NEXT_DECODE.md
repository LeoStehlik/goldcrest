# Goldcrest v2027.1.2 · Qwen3.8 Flash-Next

[Linux release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) · [Qwen4 download](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) · [Start with the model](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/SKEPTIKAL_TECHIE.md#flash-next-t2) · [Study and measurements](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02) · [Source used for the build](https://github.com/LeoStehlik/goldcrest/commit/0e4e172a721a56ac6cf45c551e401d8014355257)

Use this build for Qwen3.8 Flash-Next UD-Q4_K_XL with Alexey Fateev’s two-pass adapter on one Radeon 8060S. We tested on a Ryzen AI Max+ 395 with 128 GB of unified memory under Linux and ROCm 7.14.1. The published [R2.2 package](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) and the existing model presets stay as they were.

## Decode performance

Use `--fast-decode` for the measured path. The default launch retains the previous draft vocabulary and fixed confidence threshold. [Download the Qwen4 build separately](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1).

| Selection | R2.2 tok/s | Goldcrest tok/s | Change | Goldcrest replies matching ordinary decoding |
|---|---:|---:|---:|---:|
| All six | 33.675 | 42.966 | +27.59% | 12/12 |
| Prose | 26.818 | 32.036 | +19.46% | 6/6 |
| Code | 45.243 | 65.213 | +44.14% | 6/6 |
| 4K pair | 34.735 | 44.652 | +28.55% | 4/4 |
| 32K pair | 33.152 | 41.963 | +26.58% | 4/4 |
| 128K pair | 33.185 | 42.378 | +27.70% | 4/4 |

The six prompts include prose and code at three context lengths. The 4K, 32K and 128K labels come from the benchmark. Actual prompt lengths range from 3,669 to 175,533 tokens. We ran each worker in both orders, with a fresh process for each order and a cold conversation cache for every measured request. Each request generated 512 tokens. Both arms used the same `--ssd-experts` loading hint.

| Build | Forward tok/s | Reverse tok/s | Pooled prefill tok/s | Longest gap ms | Replies matching ordinary |
|---|---:|---:|---:|---:|---:|
| R2.2 | 33.407 | 33.947 | 624.387 | 150.240 | 4/12 |
| Goldcrest | 43.012 | 42.920 | 622.491 | 103.881 | 12/12 |

Decode speed is the number of intervals between generated tokens divided by their total duration. We count 6,132 intervals per arm, including stalls. Time to the first token and model loading stay outside that figure. This is a comparison of the two decode profiles. Some older replies differ from ordinary decoding, so the two profiles can process different continuations. The [research log](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02) also compares the four requests where R2.2 and Goldcrest gave the same answers.

Both workers completed 2,120 verification rounds and accepted 4,012 draft tokens. Goldcrest proposed 435 fewer tokens and cut the mean elapsed time per round from 85.893 to 67.320 ms. The number of gaps lasting at least 100 ms fell from 495 to 7. Prefill changed by less than one percent. When we include the time spent waiting for the first tokens and the final replies, the 12 requests took 1,380.729 seconds with Goldcrest and 1,416.427 seconds with R2.2.

From the extracted archive or the repository root, `python3 -ISB tools/tiercel/flash_next_results.py` checks the [recorded runs](https://github.com/LeoStehlik/goldcrest/tree/v2027.1.2/docs/bench-results/2027-01-02-goldcrest-flash-next) and prints these rates without using the GPU. Add `--json` for exact counts and per-prompt results.

## Run the Linux archive

Download [the Flash-Next archive](https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.2/goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz) and [its checksums](https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.2/SHA256SUMS) to an empty folder. Check both layers before running the worker. We used Ubuntu 26.04.1 x86-64, glibc 2.43, GLIBCXX_3.4.32, OpenSSL 3 and Python 3.12. This archive contains the compiled worker, the Python service and a 36,454,400-byte draft projection.

```bash
set -euo pipefail
umask 077
pkg=goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2
sha256sum --strict -c SHA256SUMS
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
python3 -ISB start.py --version
python3 -ISB tools/tiercel/flash_next_results.py
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
python -IB tools/tiercel/api_check.py
```

The results command recomputes the published rates from the included timing files. It works without a model or GPU.

### Get the runtime and model

If you already have the four shards, adapter, pack, tuned draft and ROCm libraries, set `MODEL` and `HIP` to their absolute directories and skip to [check the two modes](#check-the-two-modes).

On a fresh system, stay in the extracted Goldcrest directory. This is the runtime we tested. Keep its tuning directory inside the runtime. Both workers used hipBLAS for the hyper-connection down projection on large prompt chunks. Use the Goldcrest worker at `bin/strata` through `start.py`. The runtime download also contains older Strata executables.

```bash
curl -fL --retry 3 -o halo.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz
echo '0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454  halo.tar.gz' | sha256sum -c -
mkdir halo
tar -xzf halo.tar.gz -C halo
HIP="$PWD/halo"
LD_LIBRARY_PATH="$HIP" bin/strata --geometry
```

The geometry should be `flash_next`. Install the Hugging Face CLI (`hf`) if it is missing. The four GGUF shards take about 111 GB. Allow additional room for the pack and draft. Use a new model directory for a fresh pack.

```bash
MODEL="$HOME/models/st-flash-next"
mkdir -p "$MODEL"
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include 'UD-Q4_K_XL/*.gguf' \
  --revision 38bb39ee97821de2c9009abb7e93950eec396e66 --local-dir "$MODEL"
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
  --revision 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec --local-dir "$MODEL/adapter"
shard="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
python terminal/tools/iq_pack.py --gguf "$shard" --out "$MODEL/pack" --compat-bf16
PYTHONPATH=terminal python - "$MODEL" <<'PY'
import sys
from strata_control.drafting_fetch import ensure_tuned
draft = ensure_tuned(sys.argv[1], backend="hip")
if not draft:
    raise SystemExit("Tuned DFlash2 pack unavailable")
print(draft)
PY
```

The tuned draft download includes its own license and notice. We checked the fresh download against the tested pack byte for byte. The [Qwen Community License](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE) and [projection notice](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/notices/FLASH-NEXT-DRAFT-PROJECTION.txt) accompany the table in `data/`. The weights, adapter, DFlash2 pack and ROCm libraries are separate downloads.

### Check the two modes

Use the external model directory for both modes. The full digest check reads all four weight files. Run it once after installation.

```bash
python -ISB tools/tiercel/flash_next.py --mode fast --worker bin/strata \
  --model "$MODEL" --hip "$HIP" --projection data/flash-next-draft-r256.bin --hash-all --check
shard="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
args=(--runtime "$HIP" --pack "$MODEL/pack" --native "$shard"
      --adapter "$MODEL/adapter/ckpt_final.safetensors"
      --draft "$MODEL/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack")
python -IB start.py "${args[@]}" --check
python -IB start.py "${args[@]}" --fast-decode --check
```

Use **`--fast-decode`** for the measured decoder. The switch selects the native vocabulary, checked projection and adaptive verification width. Omitting it keeps the earlier two-pass DFlash2 setup with a reduced vocabulary and fixed confidence. The two modes use separate state directories. Start fresh with this version. Leave your earlier state where it is.

To start a local text API, set `STRATA_API_KEY` to a private value in the server’s environment, then run

```bash
python -IB start.py "${args[@]}" --fast-decode
```

The server listens on `127.0.0.1:8083` by default. Keep the state directory private. The service writes its configuration there. To choose another port use `--port`. For a local client using token IDs, add `--stdio`. The raw engine protocol accepts prepared image embeddings. The HTTP server can encode pictures for you.

### Enable still images

Add `--mmproj` to the HTTP command for either decode mode. It is optional. The Halo runtime downloaded above contains `strata-vision-hip` and `strata-vision`. This launcher checks their hashes and the Flash-Next projector before starting. Keep both reader files in the runtime directory. The Qwen4 projector and its launcher are specific to Qwen4.

From the same Bash session, stop the text server if it is running and keep the API key set. Download the 907,543,008-byte BF16 projector once. Use the same first shard as the text worker.

```bash
file=mmproj-Qwen3.8-Flash-Next-BF16.gguf
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF "$file" \
  --revision ed59f92082b1e93c0e96d60a8b11aab089b52f09 --local-dir "$MODEL"
echo "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0  $MODEL/$file" | sha256sum -c -
python -IB start.py "${args[@]}" --fast-decode --mmproj "$MODEL/$file" --check
python -IB start.py "${args[@]}" --fast-decode --mmproj "$MODEL/$file"
```

Send an `image_url` content item with a PNG data URL in a user message to `/v1/chat/completions`. The GPU reader encodes the image with a 1,024-token limit. The worker receives the image embeddings alongside the prompt. The [picture tests](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02/checks#check-the-vision-path) use two solid colours with the same text and image positions to test prefix reuse. The decode benchmark uses text only.

In a second terminal, activate the same Python environment and set the same `STRATA_API_KEY`. Run `python -IB tools/tiercel/flash_next_images.py` from the extracted directory. If you selected a different port, pass `--port` here too. The check only contacts the loopback address. It sends four small images with identical text and expects red, blue, red and blue in order.

### Benchmark the archive

For a cold benchmark from this archive use the [six speed prompts](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed). Set `INPUTS` to that directory. The harness disables the conversation cache and records all intervals between tokens.

```bash
bench=(--mode fast --worker bin/strata --model "$MODEL" --hip "$HIP"
       --projection data/flash-next-draft-r256.bin --inputs "$INPUTS")
python -ISB tools/tiercel/flash_next.py "${bench[@]}" --hash-all --check
python -ISB tools/tiercel/flash_next.py "${bench[@]}" --output forward
python -ISB tools/tiercel/flash_next.py "${bench[@]}" --reverse --output reverse
```

## Rebuild from source

The rest of this guide is for reproducing the worker and its projection. The archive already includes both.

### Prepare the worker

Check out [`v2027.1.2`](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) in a full Git clone. The build script checks out the pinned engine source in a separate directory. Install CMake, Ninja, GNU C++ with OpenMP, the ROCm SDK, OpenSSL and liburing development packages and Python 3.12. Make room for the four GGUF shards, their pack and a separate build. Stop any other model using the GPU before building and testing. The build runs GPU checks.

For a direct comparison, set `HIP` to the separate Halo runtime from [the archive instructions](#get-the-runtime-and-model). The example defaults to the SDK library directory if `HIP` is unset. Set `MODEL` to your [Flash-Next T2 model directory](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/SKEPTIKAL_TECHIE.md#flash-next-t2). It needs `UD-Q4_K_XL`, `adapter`, `pack` and `dflash2`. Existing packs can stay in place. The [full preparation steps](https://github.com/LeoStehlik/qwen-strix-halo/blob/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02/REPLAY.md#prepare-the-same-model) include the pinned revisions, packer and tuned DFlash2 pack. Set `ROCM_PATH` to your SDK and `HIP` to the directory containing the corresponding runtime libraries.

The Linux download uses `0e4e172a721a56ac6cf45c551e401d8014355257` for the engine. Its worker SHA-256 is `ba757b2ea0bf0e76ffc042cccc8878ce2a73b8d69dad0e0adc9d3f2776372670`. From the Goldcrest checkout, run these commands in Bash.

```bash
set -euo pipefail
umask 077
export GOLD="$PWD"
export WORK="$(mktemp -d "$HOME/flash-next.XXXXXXXX")"
export MODEL="$HOME/models/st-flash-next"
export ROCM_PATH=/opt/rocm
export HIP="${HIP:-$ROCM_PATH/lib}"
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
JOBS=4 bash tools/tiercel/build-pinned.sh flash-next-decode "$WORK/fast"
cat "$WORK/fast/engine-source.txt"
sha256sum "$WORK/fast/out/strata"
```

The build uses `-DGOLDCREST_FLASH_T2=ON` on a HIP loop worker for `gfx1151`. Other builds keep this switch off. The new binary needs a second opt-in at launch. Keep the existing `flash-next-t2` build target for the earlier worker.

### Make the draft projection

The CPU builder uses the output head in your second shard and a calibration matrix from 36 prompts. The matrix, code and hashes are in the study. Use the same NumPy and BLAS settings for a reproducible build.

```bash
git clone https://github.com/LeoStehlik/qwen-strix-halo.git "$WORK/research"
git -C "$WORK/research" checkout --detach 7cf55ac3b0bc853a4f357a89b1484f36e011ee62
export STUDY="$WORK/research/experiments/goldcrest-flash-next-2027-01-02"
python3.12 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install numpy==2.5.3
(
    cd "$STUDY/projection"
    export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
    shard="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
    g++ -O3 -march=native -fopenmp -fPIC -shared qmse.cpp -o "$WORK/fit.so"
    python3 -IB build.py "$shard" "$WORK/fit.so" "$WORK/f248320.bin"
)
```

The projection must contain 36,454,400 bytes with SHA-256 `6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22`. The builder checks the inputs and the output. If it reports a different digest, check the exact shard, Python environment, BLAS implementation, thread counts and compiler before continuing.

### Run a local rebuild

The [launcher](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/tools/tiercel/flash_next.py) applies the tested settings to a single worker. Use `--hash-all` on the first check. It reads all four weight files, so give it time to finish. Keep the checked files unchanged between runs.

```bash
tool="$GOLD/tools/tiercel/flash_next.py"
local_files=(--model "$MODEL" --hip "$HIP")
fast=(--mode fast --worker "$WORK/fast/out/strata" --projection "$WORK/f248320.bin")
python3 -ISB "$tool" "${local_files[@]}" "${fast[@]}" --hash-all --check
python3 -ISB "$tool" "${local_files[@]}" "${fast[@]}" --stdio "$WORK/state"
```

The second command starts the engine on standard input and output in a new directory. It opens no network port. Wait for `READY` before sending token IDs. To try the benchmark warm-up, enter the following line.

```text
GEN 16 ckpt=0 826,279,4947,494,799,1472,31347,303,4105,11,18101,539,73982,13
```

After `DONE`, enter `QUIT`. Choose a fresh directory next time. This mode disables benchmark traces and uses the same zero conversation cache as the speed test. It leaves the desktop, server and saved conversations alone. For machine-readable examples see [the client](../tools/tiercel/bench_decode.py).

The launcher sets `GOLDCREST_FLASH_T2=1`, `GOLDCREST_FLASH_PROJECTION` and `STRATA_DF2_HEAD=native`. It uses `--serve`, `--loop-passes 2`, tiled value heads, linear DFlash2, `--spec 8` and no separate draft vocabulary. Startup checks the shape, head, adapter and projection. See [the file list](../tools/tiercel/flash_next_files.json) for the exact artifacts. An explicit `--draft-conf` in a manual engine launch overrides the adaptive width rule.

## Repeat the speed test

```bash
git clone https://github.com/JohannesBertens/strix-benchmarks.git "$WORK/prompts"
git -C "$WORK/prompts" checkout --detach 2b048ecd0f2e9a0936e390e605890e3b55034d17
both=("${local_files[@]}" "${fast[@]}" --inputs "$WORK/prompts/data/speed")
python3 -ISB "$tool" "${both[@]}" --output "$WORK/forward"
python3 -ISB "$tool" "${both[@]}" --reverse --output "$WORK/reverse"
```

Each result directory contains `plan.json`, `timing.jsonl`, a worker log and a trace. Keep the raw directories private because the trace contains token IDs. For matching controls, use `--mode stock` with R2.2 and `--mode ordinary` with the reference worker. Both omit `--projection`. Keep the loading options identical. Use `--mmap-only` on every arm to omit the shared `--ssd-experts` hint. See [the study](https://github.com/LeoStehlik/qwen-strix-halo/blob/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02/REPLAY.md#verify-the-inputs-and-run) for the comparison command and controls.

## How the opt-in changes a decode step

- The draft uses a rank-256 projection to screen all 248,320 native rows. It re-scores 3,880 candidates per position against the full-width Q8_0 head and sends the best 16 to the existing selector. Only the draft sees the projection. The model still makes the final token decision.
- For eligible greedy requests, the worker weighs the estimated chance of accepting another proposed token against its verification time. The limit stays at seven proposals plus the anchor.
- The eight-row decode path accumulates the adapter projections in the same order as short windows. Eight-token prompt reads keep their original arithmetic. The worker keeps separate graphs for these operations.
- The worker records small updates to the recurrent state for both passes and applies them in order. Specialised kernels cover the workspace mixer, hyper-connections, routed experts and attention.
- On the tested host, rounding the average expert size down left the automatic allocation 16,384 bytes short of the last expert. The worker restores that amount only if the original budget covers it. It can still run with fewer resident experts. Changing residency can change some scores, so match cache capacity when comparing numerical results.

## What matched ordinary decoding

The reference runs both passes with neural drafts, suffix proposals and lookup disabled. The fast worker matched all 6,144 emitted tokens in the two timed orders. The ordinary comparison reuses the recorded six-prompt run with automatic expert capacity. Its replies also matched a separate ordinary R2.2 run. The score checks below compared complete vectors with all 24,576 experts resident.

| Independent check | Result |
|---|---|
| 112 JSON and arithmetic questions | Both workers answered 67 correctly. All 10,947 tokens matched, including a long repetition. |
| Forced verification widths | 354 full score vectors matched the width-one reference in a diagnostic build. |
| Switching between one and two passes | All 302 scored decisions matched. |
| Warm sessions, forks, saves, restores and cancellation | 1,921 shared positions matched. Cancellation is asynchronous, so we compare the common prefix and then check retries and continuations. |
| Sampling with fixed seeds | 1,792 score vectors and sampled tokens matched. The sampler chose a token below the top score 166 times. |
| Image inputs | All eight colour answers were correct. All 404 score vectors matched with the same cache splits. |
| Prompt boundaries | All 60 vectors matched when both workers read each prefix at the same boundary. |

Changing the split between reading and reusing a prompt can move individual scores even in ordinary decoding. So can moving an expert off the GPU. These checks cover one quantisation, one adapter and the tested inputs. They do not establish equal quality on all prompts or hardware. See the [procedures and fingerprints](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02/checks).

## Recreate the Linux archive

Use the `v2027.1.2` checkout for the release files and its pinned engine for the worker. The packaging script requires the release worker hash, the projection hash and the original license bytes. A build made with a different compiler may produce a different worker. For a local rebuild, use the direct worker commands above.

```bash
cd "$GOLD"
curl --fail --location --output "$WORK/LICENSE-Qwen.txt" \
  https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE
bash tools/tiercel/package-flash-next.sh "$WORK/fast/out/strata" "$WORK/archive" \
  "$WORK/f248320.bin" "$WORK/LICENSE-Qwen.txt"
(cd "$WORK/archive" && sha256sum --strict -c SHA256SUMS)
```

`BUILD.json` records the Goldcrest version, model, engine commit, control commit and file identities. The underlying engine reports its inherited protocol version. Use `python3 -ISB start.py --version` to identify the Goldcrest build.
