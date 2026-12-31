# Goldcrest 2026.12.6 for Qwen4 on AMD Strix Halo

**90.17 generated tokens/s** on six prose and code prompts with the optional DFlash2 pack. The two shortest prompts together reached **95.78 tok/s**. We ran Qwen4-35B-A3B on a Ryzen AI Max+ 395 with 128 GB of unified memory and one Radeon 8060S. The standard launch still uses MTP at depth three.

[Download the Linux release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) · [Check the measurements](https://github.com/LeoStehlik/goldcrest/tree/v2026.12.6/docs/bench-results/2026-12-31-goldcrest-release) · [Research and reproduction files](https://github.com/LeoStehlik/qwen-strix-halo/tree/75ea9957faf613e93f0ab504d5c6d5c9262a75c6/experiments/goldcrest-qwen4-2026-12-31)

## What do the numbers mean?

We sent the worker six fixed prompts between 3,669 and 175,533 tokens. Each ended the thinking section. We requested greedy generation with a limit of 512 new tokens per answer. All six reached the limit. The benchmark divides the 3,066 intervals between successive tokens by their total duration of 34.001 seconds. It counts every pause between the first and last token of each answer. It excludes loading, prompt reading, time to the first token and the HTTP server.

| Goldcrest on these six prompts | Prose tok/s | Code tok/s | All six tok/s | Replies matching ordinary 2026.12.5 |
|---|---:|---:|---:|---:|
| 2026.12.5 ordinary | 45.10 | 44.77 | 44.93 | reference |
| 2026.12.5 fixed DFlash2 | 57.19 | 97.42 | 72.07 | 0/6 |
| 2026.12.5 default MTP | 54.03 | 74.95 | 62.79 | 0/6 |
| 2026.12.6 default MTP | 54.52 | 75.34 | 63.26 | 0/6 |
| 2026.12.6 optional DFlash2 | 70.25 | 125.86 | 90.17 | 6/6 |

The 90.17 tok/s result is one timed pass. It recorded draft verification counts and retained all pauses, including the longest at 52.62 ms. The two default MTP runs produced the same 3,072 tokens as each other, with different continuations from ordinary decoding on all six prompts. Low-priority CPU tests were running during those two MTP checks, so the 0.47 tok/s difference tells us little about changes in speed.

The fixed DFlash2 comparison used the 2026.12.5 worker with a confidence threshold of 0.35. Both configurations use the same draft pack. The new setup scored **25.1% higher** on these inputs. The answers changed, which also changes how often the draft succeeds. The ordinary comparison holds all **3,072 generated token IDs** fixed. The default MTP launch and the optional DFlash2 launch can give different answers.

### Answer checks

With DFlash2, all **112 answers** and **4,491 generated tokens** in a separate grading run matched ordinary 2026.12.5. This includes every mistake. The direct-answer scores were low. High effort helped on these questions.

| Task | Correct with either worker | Matching answers |
|---|---:|---:|
| Strict JSON, direct | 17/64 | 64/64 |
| Strict JSON, high effort | 7/8 | 8/8 |
| Integer maths, direct | 4/20 | 20/20 |
| Integer maths, high effort | 19/20 | 20/20 |

The new profile also recovered one correct direct JSON answer lost by the earlier fixed DFlash2 setup (16/64 to 17/64), with no losses on the 72 JSON cases. A second run through the launcher again matched all 112 ordinary outputs.

With the normal conversation cache enabled, both release modes reproduced their own cold replies on three prefix tests each. A separate API test alternated between two long synthetic conversations. Both modes and the earlier release gave the right five digits in all 18 replies. On the first return to each thread, all three reread the entire prompt. On the second return they reused 163,840 and 32,768 tokens respectively.

A separate diagnostic compared the entire vector of 248,320 FP32 scores at each of 476 selected decisions, including branches of the draft tree. All 476 matched ordinary 2026.12.5. Dumping scores uses the dense output projection. The normal greedy run uses a bounded search over the target vocabulary. We checked the normal run by comparing emitted tokens. These finite checks cannot guarantee identical answers on other prompts, sampling settings or hardware.

### Prompt reading and precision

We also timed prompt processing with exact 32,768- and 131,072-token inputs. Each profile started a fresh worker and read both prompts without a cache hit. The replies stopped after four tokens and matched across all four runs for each input.

| Profile in run order | 32,768 tokens | 131,072 tokens |
|---|---:|---:|
| 2026.12.5 MTP | 10.69 s | 40.70 s |
| 2026.12.6 DFlash2, first | 9.70 s | 42.66 s |
| 2026.12.6 MTP | 10.64 s | 40.44 s |
| 2026.12.6 DFlash2, second | 12.56 s | 40.53 s |

Other CPU tests ran in the background. Treat these as functional checks. The 32K DFlash2 readings varied by 2.86 seconds on unchanged inputs.

The wide profile uses 32,768-row batches. All 10,240 experts stay resident. The Q8_0 backbone, BF16 per-layer embeddings (PLE), INT8 KV cache, 262,144-token context and single target pass stay in place. The wide expert kernels use FP16 inputs and intermediates with FP32 accumulation. In the [previous prefill study](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/docs/QWEN4_GOLDCREST.md), 2026.12.5 read 32,768 tokens in 9.160 s on average across six reads (3,577 tok/s). Compared with 2026.12.4, first-token score vectors changed on 17 of 71 requests although all 367 generated IDs matched. Those are historical results for that prefill change.

## Install on Linux x86-64

Use one 40-CU gfx1151 device and the matching ROCm runtime. We tested on Ubuntu 26.04.1 with glibc 2.43, GLIBCXX_3.4.32, OpenSSL 3 and ROCm 7.14.1. The archive contains the text worker, launcher, tests and Control. Obtain the model, draft weights and ROCm separately. Keep the existing installation in its own directory.

Download the tarball and `SHA256SUMS` into an empty directory. Check both layers of checksums.

```bash
sha256sum --strict -c SHA256SUMS
pkg=goldcrest-v2026.12.6-gfx1151-qwen4-q8-bf16
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
python3 -ISB tools/tiercel/qwen4_decode.py --package .
```

Follow the [runtime setup](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/docs/SKEPTIKAL_TECHIE.md#runtime) and [Q8_0 plus BF16 preparation](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) for a first installation. Existing compatible Qwen4 files work with either mode. Set `RUNTIME` to the directory containing the HIP libraries and the tuning file. Use Bash for the commands below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
D="$HOME/models/st-qwen4"
args=(--runtime "$RUNTIME" --pack "$D/pack" --native "$D/trunk40.gguf"
      --ple "$D/engram/Qwen4-35B-A3B-engram-BF16.gguf_file" --mtp "$D/mtp")
python start.py --check "${args[@]}"
```

### Choose the draft mode

For the default MTP mode, leave `draft` empty. No extra files are needed.

```bash
draft=()
```

For the measured DFlash2 mode, use [RadixArk’s Qwen4-35B-A3B-DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187). Set `RADIX` to the local directory containing `model.safetensors` and `config.json` from that revision. If you have the exact pack already, skip packing. The launcher checks its SHA-256 and writes the draft vocabulary to private state. Keep `--mtp` in the common arguments. This profile uses DFlash2 with the MTP fallback disabled. The Q4_0 pack is 222,655,488 bytes.

```bash
PACK="$D/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
python terminal/tools/dflash2_pack.py "$RADIX/model.safetensors" "$RADIX/config.json" "$PACK" \
  --q4_0 --q4_0-selector
echo "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b  $PACK" | sha256sum --check
draft=(--dflash2 "$PACK")
python start.py --check "${args[@]}" "${draft[@]}"
```

### Start the server

Stop an existing worker before loading a new one. The local API listens on `127.0.0.1:8083` and uses the model name `qwen4-35b-a3b-q8_0`. Keep the generated API key private. The server defaults to high reasoning effort and one active request. The RAM conversation cache has an 8 GiB ceiling and four slots. The public speed test uses a different workload with thinking closed and conversation caching disabled.

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python start.py "${args[@]}" "${draft[@]}"
```

For a 4K prefill fallback run `python start.py --prefill-mode parallel "${args[@]}"` without `--dflash2`. It restores automatic expert capacity and the file-backed PLE path. The `serial` and `reference` profiles remain available. The optional draft pack requires `wide`. The 4,096-token replay spacing is independent of the wide batch size. To roll back the binary, start [2026.12.5](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) from its own directory and state.

## Reproduce the speed test

Use the six `.ids` files under `data/speed` in [Johannes Bertens’s Strix benchmarks](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed). Set `INPUTS` to that directory. Stop the server first. From the extracted release, use the same `args` and `PACK` as above.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python tools/tiercel/bench_decode.py --package . --inputs "$INPUTS" --output run.jsonl \
  -- "${args[@]}" --dflash2 "$PACK"
python tools/tiercel/bench_decode.py --package . --inputs "$INPUTS" --reverse --output reverse.jsonl \
  -- "${args[@]}" --dflash2 "$PACK"
```

Each benchmark starts a fresh worker and checks the six input hashes, token counts, cache use and stopping conditions. It writes one row per response including every inter-token interval in nanoseconds. Choose new output names for additional runs. Add `--limit 1024` before `--` for the longer test. Omit `--dflash2 "$PACK"` to measure default MTP.

Use the saved 512-token reference answers to check a local run in either order. The comparison reports throughput, verifies the inputs and token counts, and names any changed answers. Add `--mtp` for the default 512-token MTP comparison.

```bash
python3 -ISB tools/tiercel/qwen4_decode.py --package . --compare run.jsonl
```

## How it works

The drafter proposes a tree of likely continuations. Only the draft uses the smaller 66,856-token vocabulary. A three-bit projection shortlists candidates for a Q8_0 re-score. The target still chooses from all 248,320 tokens. The worker decides how many proposals to check from the recent acceptance rate, depth of each branch and measured cost of verifying one to eight rows.

Short prompt windows retain the three-row arithmetic of the reference. The worker aligns the order of reductions across verification widths, fuses two hyper-connection operations, overlaps shared-expert work, and reuses the saved FP32 updates for accepted recurrent states. It also includes the [five earlier kernel changes](https://github.com/LeoStehlik/goldcrest/blob/3964ab7e497281e249cf0d3675f92da0c9fda300/docs/QWEN4_DECODE.md). `BUILD.json` records the separate opt-in settings. The launcher clears inherited engine switches.

## Rebuild

Use a Git clone with history, a matching ROCm SDK, OpenSSL and liburing development headers. Set `ROCM_PATH` to the SDK root. The build script extracts the pinned engine tree and runs the HIP checks. The packager verifies the measured binary digest. Another compiler or library version can change the bytes.

```bash
git clone --branch v2026.12.6 https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_decode.py
bash tools/tiercel/build-pinned.sh qwen4-decode build-decode
sha256sum build-decode/out/strata
bash tools/tiercel/package-goldcrest.sh build-decode/out/strata dist-decode
```

Engine commit `3f242502a4162d3dc62cda2cbab8d51aa55304c3`. Worker SHA-256 `9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac`.
