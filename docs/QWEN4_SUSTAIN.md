# Goldcrest 2027.1.1 for Qwen4 on AMD Strix Halo

[Linux release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) · [Raw measurements](https://github.com/LeoStehlik/goldcrest/tree/v2027.1.1/docs/bench-results/2027-01-01-goldcrest-sustain) · [Research and reproduction](https://github.com/LeoStehlik/qwen-strix-halo/tree/64419bc8cb82864bb723cac130bade63b83c5b8b/experiments/goldcrest-qwen4-2027-01-01)

Run Qwen4-35B-A3B on a Ryzen AI Max+ 395 with 128 GB of unified memory and one Radeon 8060S. The standard launch uses three-token MTP. Use `--dflash2 PACK` to enable the new decode path. If you already have the v2026.12.6 draft pack, keep it.

**100.597 generated tokens/s** across four full runs with DFlash2, 11.56% above the v2026.12.6 checkpoint on the same six prompts. We timed 12,264 intervals between tokens over 121.912774 seconds. The two reverse runs fell below 100 tok/s. Use the pooled rate for this mix. Individual workloads vary.

## What we measured

The inputs are three prose and three code prompts ranging from 3,669 to 175,533 tokens. Each ends the thinking section. The worker starts fresh for each pass, warms up with 16 tokens, then generates 512 tokens greedily on every input. We disabled the conversation cache and separated requests with a one-token call. Each prompt contributes 511 timed intervals. We count all pauses after the first token. Loading the worker, reading the prompt, time to the first token and HTTP are outside the measurement.

| DFlash2 pass | Decode seconds | tok/s | Longest gap, ms | Sum of waits for first token, s |
|---|---:|---:|---:|---:|
| Forward 1 | 30.658027 | 100.006 | 1287.29 | 123.279 |
| Reverse 1 | 31.020988 | 98.836 | 40.88 | 124.148 |
| Reverse 2 | 30.894383 | 99.241 | 55.94 | 124.555 |
| Forward 2 | 29.339377 | 104.501 | 38.96 | 124.189 |
| **All four** | **121.912774** | **100.597** | **1287.29** | **496.171** |

The first run included a 1,287 ms gap during the short code prompt. The driver reported a 1,254 ms pause for memory movement during that request. The reverse passes had smaller individual gaps and slower verification across many steps. We have no single explanation for that variation.

| Six-prompt mix | Prose tok/s | Code tok/s | Overall tok/s | Passes |
|---|---:|---:|---:|---:|
| Ordinary v2026.12.5 | 45.10 | 44.77 | 44.93 | 1 |
| MTP v2026.12.6 | 54.52 | 75.34 | 63.26 | 1 |
| DFlash2 v2026.12.6 | 70.25 | 125.86 | 90.17 | 1 |
| MTP v2027.1.1 | 54.91 | 76.02 | 63.76 | 1 |
| DFlash2 v2027.1.1 | 79.67 | 136.43 | 100.60 | 4 |

All 12,288 DFlash2 tokens matched the corresponding ordinary v2026.12.5 output. The MTP run matched all six previous MTP replies. MTP and ordinary decoding produce different sequences here. The earlier **103.569 tok/s** result came from two runs of the [lab checkpoint](https://github.com/LeoStehlik/qwen-strix-halo/tree/64419bc8cb82864bb723cac130bade63b83c5b8b/experiments/goldcrest-qwen4-2027-01-01/measurements/checkpoint.jsonl). The four release runs use the frozen worker and packaged launcher and are reported separately.

## Did the answers change?

Across the 112 cases below, all 4,491 generated tokens matched ordinary v2026.12.5. The comparison covers complete answers, including formatting and mistakes.

| Task | Correct on both | Identical answers |
|---|---:|---:|
| Strict JSON, direct | 17/64 | 64/64 |
| Strict JSON, high effort | 7/8 | 8/8 |
| Integer maths, direct | 4/20 | 20/20 |
| Integer maths, high effort | 19/20 | 20/20 |

A separate diagnostic used an 8,192-token context and recorded all 248,320 FP32 scores at 476 committed positions in four prompts. Every score matched bit for bit. Recording scores changes the work done by the output layer, so we excluded that diagnostic from timing. Four additional comparisons yielded the same 2,052 tokens as the lab checkpoint. We used those tasks in development.

These checks establish agreement on the recorded inputs and settings. They cannot establish exactness for every prompt, sampled decoding, vision or a different device.

The session checks compared the same request boundaries with v2026.12.6. All 26 complete calls and the shared prefixes of four cancellations matched. Both packaged versions reused exactly the same token counts on all 30 requests, with hits on 20. This includes extending replies, branching, saving to a temporary file, restoring, cancelling and retrying. Ten extended requests matched all 563 output tokens when we repeated them with the cache disabled. Six differed from leaving generation uninterrupted, as they had on v2026.12.6.

## Install on Linux x86-64

Use one 40-CU gfx1151 device and the matching ROCm runtime. We tested on Ubuntu 26.04.1 with glibc 2.43, GLIBCXX_3.4.32, OpenSSL 3 and ROCm 7.14.1. The archive contains the text worker, launcher, tests, Control and the draft projection table. Obtain the model, draft weights and ROCm separately. Extract into a new directory. Keep your previous installation and state together to roll back.

Download the tarball and `SHA256SUMS` into an empty directory. Check both layers of checksums.

```bash
sha256sum --strict -c SHA256SUMS
pkg=goldcrest-v2027.1.1-gfx1151-qwen4-q8-bf16
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
python3 -ISB tools/tiercel/qwen4_sustain.py --package .
```

Follow the [runtime setup](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/SKEPTIKAL_TECHIE.md#runtime) and [Q8_0 plus BF16 preparation](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) for a first installation. Existing compatible Qwen4 files work with either mode. Set `RUNTIME` to the directory containing the HIP libraries and the tuning file. Use Bash for the commands below.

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

For the measured DFlash2 mode, use [RadixArk’s Qwen4-35B-A3B-DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187). Set `RADIX` to the local directory containing `model.safetensors` and `config.json` from that revision. If you have the exact pack already, skip packing. The launcher checks the pack and the 14,902,912-byte table in `data/qwen4-draft-r256.bin`. It writes the 99,624 draft token IDs to private state. The old 66,856-ID file is incompatible. The same external pack works on both releases. Keep `--mtp` in the common arguments. This profile uses DFlash2 with the MTP fallback disabled. The Q4_0 pack is 222,655,488 bytes.

```bash
PACK="$D/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
python terminal/tools/dflash2_pack.py "$RADIX/model.safetensors" "$RADIX/config.json" "$PACK" \
  --q4_0 --q4_0-selector
echo "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b  $PACK" | sha256sum --check
draft=(--dflash2 "$PACK")
python start.py --check "${args[@]}" "${draft[@]}"
```

### Add image input

For still images, follow the [Qwen4 vision guide](https://github.com/LeoStehlik/goldcrest/blob/main/docs/QWEN4_VISION.md). Install the optional readers in the extracted folder and download the BF16 image projector. Use `python vision/start.py --mmproj "$D/mmproj-BF16.gguf" "${args[@]}" "${draft[@]}"` in place of the text launch below. The guide includes an API check with two pictures.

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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/tiercel/bench_decode.py --package . --inputs "$INPUTS" --output run.jsonl \
  -- "${args[@]}" --dflash2 "$PACK"
python tools/tiercel/bench_decode.py --package . --inputs "$INPUTS" --reverse --output reverse.jsonl \
  -- "${args[@]}" --dflash2 "$PACK"
```

Each benchmark starts a fresh worker and checks the six input hashes, token counts, cache use and stopping conditions. It writes one row per response including every inter-token interval in nanoseconds. Choose new output names for additional runs. Add `--limit 1024` before `--` for the longer test. Omit `--dflash2 "$PACK"` to measure default MTP.

Use the saved 512-token reference answers to check a local run in either order. The comparison reports throughput, verifies the inputs and token counts, and names any changed answers. Add `--mtp` for the default 512-token MTP comparison.

```bash
python3 -ISB tools/tiercel/qwen4_sustain.py --package . --compare run.jsonl
```

Run the same two commands again with new output names in reverse then forward order for the four-pass test. Each pass gets an empty process and a private state directory. The warm-up and the separators are excluded. Compare each file separately. To pool them, divide the number of intervals in all four files by the sum of their durations in seconds.

## How it works

The same external DFlash2 model proposes a tree. The new draft screen projects 2,048 inputs to 256 components and ranks 99,624 candidates using four-bit values. The previous screen covered 66,856 candidates. The shortlist can change which tokens the drafter proposes. The target still checks against all 248,320 tokens. A cost estimate chooses how many proposals to check together, up to eight rows.

The verifier moves scales and quantized expert values to separate parts of the same panel in GPU memory. The worker checks the conversion against the original blocks and checks its kernels on the loaded device. It reads upcoming weights on a separate stream while the current layer runs. The recurrent layers retain a short ordered history of accepted updates between checks. The model files on disk stay unchanged.

The wide path keeps all 10,240 experts resident. It uses a Q8_0 backbone, BF16 per-layer embeddings, FP16 expert inputs and intermediates, FP32 accumulation, INT8 KV and a 262,144-token context. Prompt batches can span 32,768 rows with replay boundaries every 4,096 rows. [The earlier prefill study](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/docs/QWEN4_GOLDCREST.md) records score differences from v2026.12.4. The comparisons here use the v2026.12.5 ordinary decoder as the reference.

## Rebuild

Use a Git clone with history. Set `ROCM_PATH` to the matching ROCm SDK root and install OpenSSL and liburing development headers. The build script extracts the pinned engine tree and runs the HIP checks. The packager accepts the measured binary and projection by SHA-256. Changing compilers or libraries can change the bytes.

```bash
git clone --branch v2027.1.1 https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_sustain.py
bash tools/tiercel/build-pinned.sh qwen4-decode build-decode
sha256sum build-decode/out/strata
```

To package that build, set `PROJECTION` to the absolute path of `data/qwen4-draft-r256.bin` from the verified release or [regenerate it from the calibration data](https://github.com/LeoStehlik/qwen-strix-halo/tree/64419bc8cb82864bb723cac130bade63b83c5b8b/experiments/goldcrest-qwen4-2027-01-01/projection).

```bash
bash tools/tiercel/package-goldcrest.sh build-decode/out/strata dist-decode "$PROJECTION"
```

| Component | Identifier |
|---|---|
| Engine commit | `b5726838c66b1706b148e7fdbe2348ec7f27c0c0` |
| Worker SHA-256 | `d2f56a39518d026e82213b270108e2a6c849e5ac2d2c0d43a6fec333dc9764eb` |
| Draft pack SHA-256 | `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b` |
| Draft vocabulary SHA-256 | `babbc134538fd9a85f9ee812cdcf51c910ea324d7acf94a94cc1afee981617d9` |
| Projection SHA-256 | `2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a` |

The archive includes the [modified draft table notice](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/notices/QWEN4-DRAFT-PROJECTION.txt) and the Apache 2.0 license in `data/`. Check the release checksum before extracting. For a rollback, stop the worker and start [v2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) in its own directory with its own state.
