# Goldcrest 2026.12.5 for Qwen4 on AMD Strix Halo

**About 3,600 tok/s prefill on Strix Halo.** Qwen4 Q8_0 read 32,768 tokens in **9.16 seconds** on a Ryzen AI Max+ 395 with 128 GB. Upstream Strata v0.2.45 took 15.35 seconds in the earlier two-read test. We used the same token IDs, Q8_0 backbone and BF16 per-layer embeddings.

[Get the Linux build](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) or [check the measurements](https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30).

| Loaded worker | Mean prefill | Tokens/s | 32K reads |
| --- | ---: | ---: | ---: |
| Goldcrest 2026.12.5 | 9.160 s | 3,577.3 | 6 |
| Strata v0.2.45, upstream on 29 December | 15.350 s | 2,134.7 | 2 |
| Skeptikal Strata 2026.12.4, our previous build | 16.500 s | 1,985.9 | 6 |
| Gufo 0.45.0 | 9.334 s | 3,510.6 | 6 |

Each engine reported zero reused prompt tokens. For the six-read tests we used two launches and three reads per launch, including the first at 32K. Each engine reports its own prefill time. A chat application also spends time on routing, generation and tools. Cached follow-ups can avoid most of this work.

The speed work also improved the accuracy of our expert calculations. Relative RMS error against a scalar FP64 reference fell from 1.223% on our old INT8 path to 0.052% on the FP16 path, across 2,812 sampled rows. We did not measure upstream’s expert error or a change in reasoning quality.

## What changed

We kept the Q8_0 backbone, BF16 per-layer embeddings (PLE), INT8 KV cache and a single pass through the model. The new `wide` profile uses 32,768-row prefill batches. It holds the expert weights in the layout the Radeon 8060S uses, puts the 38.1 GiB PLE table in RAM, and processes the next layer’s input as it combines expert results. This cuts intermediate reads and writes. The existing replay checkpoints still occur on 4,096-row boundaries.

**Precision changed.** The wide expert kernels take FP16 activations and intermediate values with FP32 accumulation. The previous profile requantised activations for integer matrix instructions. Tiling and reduction order also changed. The 367 generated IDs on 71 test requests matched 2026.12.4. The full first-token score vector differed on 17 of those requests. Another 50 one-token requests separated test cases. The suite cannot establish general answer quality or equality on longer generations.

This profile targets one Linux `gfx1151` device with 128 GB of unified memory and space for all 10,240 experts. Use the 4K profile below if that much memory is unavailable. The binary targets the Radeon 8060S. We have no results on other AMD GPUs.

## Install on Linux x86-64, gfx1151

1. On a host with glibc 2.43, GLIBCXX_3.4.32 and OpenSSL 3, download the [Qwen4 archive and SHA256SUMS](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) into a clean directory. Keep an existing working installation intact.
2. Check both layers of checksums and verify the worker identity.

```bash
sha256sum --strict -c SHA256SUMS
pkg=goldcrest-v2026.12.5-gfx1151-qwen4-q8-bf16
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
```

3. Use your existing compatible ROCm runtime and prepared Qwen4 files. For a first installation follow the [runtime](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/docs/SKEPTIKAL_TECHIE.md#runtime) and [Q8_0 plus BF16 preparation](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) steps in the setup guide. Weights and ROCm libraries are separate. Point RUNTIME at the library directory containing the tuning file.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
D="$HOME/models/st-qwen4"
args=(--runtime "${RUNTIME:?Set RUNTIME to the Halo library directory}" --pack "$D/pack"
      --native "$D/trunk40.gguf" --ple "$D/engram/Qwen4-35B-A3B-engram-BF16.gguf_file"
      --mtp "$D/mtp")
python start.py --check "${args[@]}"
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python start.py "${args[@]}"
```

The text API listens on loopback port 8083, model `qwen4-35b-a3b-q8_0`. One slot, MTP depth 3, high reasoning, INT8 KV and the 8 GiB conversation cache ceiling remain in place. The archive excludes the optional vision worker.

## Choose a profile

The default is `--prefill-mode wide` with padded replay. Run `python start.py --check "${args[@]}"` to see the resolved command. Check for `--expert-cache 10240 --mmap-experts --prefill 32768 --ple-io ram` and the startup message `Goldcrest: gfx1151 resident prefill`. The 4K replay spacing is independent of the batch size. The launcher clears inherited engine switches.

For the previous settings use `python start.py --prefill-mode parallel "${args[@]}"`. This restores 4,096-row batches, automatic expert capacity and the file-backed PLE path together. The `serial` mode also disables the two side streams. The `reference` mode disables expert tiles and the BF16 gate path. Use these profiles for the earlier arithmetic checks, alternative replay schedules or optional SSD persistence. Stop the old process before starting a replacement. For a binary rollback, keep [2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) in its own directory.

## Verify the numbers

Run this in the unpacked release with the Python standard library. It checks the worker digest, the inputs, the six timings per engine, the generated IDs and the replay pairs.

```bash
python3 -ISB tools/tiercel/qwen4_goldcrest.py --package .
```

## Rebuild from source

Use a Git clone with history. The [build dependencies](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/docs/SKEPTIKAL_TECHIE.md) include the ROCm toolchain, OpenSSL and liburing development headers. The build script extracts the pinned engine tree from Git. The package script checks for the measured binary digest. Another compiler or library version can change the bytes.

```bash
git clone --branch v2026.12.5 https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_goldcrest.py
bash tools/tiercel/build-pinned.sh qwen4-wide build-wide
sha256sum build-wide/out/strata
bash tools/tiercel/package-goldcrest.sh build-wide/out/strata dist-wide
```

Engine commit `5e4005bb91e3364f56bad1de4648ff3a251799d9`. Measured worker SHA-256 `9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a`.
