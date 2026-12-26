# Glimmer T2 on Strix Halo

**An opt-in experiment for Linux on the Radeon 8060S (gfx1151).** A 122.42 MiB adapter lets Muse Glimmer 1.5 revisit 16 layers while reusing Meta’s packed INT4 matrices. The downloadable weights for the target and the optional DFlash-2 assistant stay with their original publisher. This experiment runs text only and adds no chat history service.

The first question was practical. Could we get closer to the accuracy of extended reasoning by spending more time inside each model step? On 72 synthetic questions with fixed tool results, requiring an immediate answer, stock got 60 right and the locally trained adapter got 69. Stock xhigh got 72. Giving the adapter xhigh as well took longer and gave the same 72 correct answers.

| Same 72 questions | Correct | Output tokens | Sum of uncached request times |
| --- | ---: | ---: | ---: |
| R5.3 immediate | 60 | 198 | 165.97 s |
| T2 immediate | 69 | 198 | 241.88 s |
| R5.3 xhigh | 72 | 13,647 | 282.31 s |
| T2 xhigh | 72 | 12,150 | 374.56 s |

All four runs used greedy generation, the official assistant, a loaded worker, one active slot, a 131,072-token context and 2,048-token prefill chunks. Each request started with zero reused prompt tokens. Worker startup is excluded. We force the final-answer header for immediate responses. The three extra prompt IDs account for the difference between the two templates. Selecting `--effort low` still permits reasoning. The normal server starts with xhigh.

The nine immediate gains came from five change-tracking problems, three invoices and one priority decision. All 60 earlier successes survived. The [original test inputs and method](https://github.com/LeoStehlik/skeptikal-strata/tree/f55a28b7fa34eba6270416e3033d5db2b338b1b2/docs/bench-results/2026-12-25-glimmer-r52-gfx1151) cover six problem families. An improvement on this test alone cannot establish better coding, conversational judgement or tool use.

## Run the experiment

Use the two unpacked archives in separate directories. Run the following in the unpacked runtime directory. Use a Linux Python 3.12 environment with the C++ runtime, OpenSSL and a compatible gfx1151 build of ROCm. Our test environment used ROCm 7.14.1. Set `ROCM_PATH` to your installation root.

```bash
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib:$LD_LIBRARY_PATH"
export MODELS="$HOME/models/muse-glimmer-1.5"
export T2="/path/to/unpacked-adapter-directory"

# The manifest covers every file in this worker archive.
sha256sum --quiet --check SHA256SUMS
python3 -ISB tools/tiercel/glimmer_loop_check.py --adapter "$T2"
python3 -ISB tools/tiercel/glimmer_weights.py "$MODELS" --draft
python3 -ISB tools/tiercel/glimmer_loop_check.py --adapter "$T2" --model "$MODELS/INT4"
```

The weights check reads your local files. The [official Meta repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and its assistant are pinned in `tools/tiercel/glimmer_weights.json`. Omit `--draft` and the separate assistant argument below if you only have the target. The last inspection command checks the geometry and adapter without loading a GPU model. Look for `passes=2 visits=68` and the expected SHA-256.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
export STRATA_API_KEY="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python tools/tiercel/glimmer.py \
  --model "$MODELS/INT4" --draft "$MODELS/INT4-assistant" \
  --exe "$PWD/bin/strata-muse-glimmer-loop" \
  --loop-adapter "$T2/adapter.safetensors" --port 18262
```

This starts a private endpoint on `127.0.0.1:18262` with the model ID `muse-glimmer-1.5-30b-int4-loop2`. Add `--plan` before starting to see the resolved command. To return to stock, stop the test process and launch again without `--exe` and `--loop-adapter`. The normal model ID ends in `-int4`. No routing changes, boot services or downloads occur when verifying a package.

## How the second pass works

| Physical layers, zero-based | Visits, zero-based | Weights |
| --- | --- | --- |
| 0–17 | 0–17 | Frozen target |
| 18–33 | 18–33 | Frozen target |
| 18–33 again | 34–49 | Same target, plus learned entry, mixers and low-rank updates |
| 34–51 | 50–67 | Frozen target |

Each visit owns its KV state and keeps the original layer’s attention type and rotary settings. The added core has a rank-32 entry, four mixers and rank-16 updates on seven projections per repeated layer. FP32 adapter math runs alongside the native W4A8 base. The global KV cache remains packed into four bits and the sliding cache remains FP16. Each DFlash feature comes from the final visit to the corresponding physical layer. The five assistant taps move from 1, 13, 25, 37, 49 to 1, 13, 41, 53, 65.

In our test the runtime reported 916,455,424 bytes of state for stock and 1,159,725,056 for T2 at 131,072 context. This is separate from the adapter and transient working buffers. A second resident process requires its own model allocation. The worker does not accept `--vision` or `--prompt-lookup` with a sidecar.

## Rebuild from the source checkout

Use two new build directories. The build downloads pinned source archives if missing. The normal build leaves the experiment off. The experimental build adds the HIP implementation and a separate test probe.

```bash
BUILD_DIR="$PWD/out-native" bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
  -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
  -DSTRATA_MUSE_LOOP_EXPERIMENT=OFF -DSTRATA_MUSE_LONG_SEGMENTS=OFF
BUILD_DIR="$PWD/out-loop" bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
  -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
  -DSTRATA_MUSE_LOOP_EXPERIMENT=ON -DSTRATA_MUSE_LONG_SEGMENTS=OFF
```

The standalone package verifier recognises the two measured worker hashes. A build from another compiler may have a different hash and needs its own verification. To reproduce the package, use `tools/tiercel/package-glimmer-loop.py --help` from a checkout. Keep the installer, regular R5.3 package and running service separate from the experiment.

This experiment builds on [Niko Veit’s Strata](https://github.com/Niko1221/Strata), [Francesco Moca’s Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea) and [Jesús Gulfo’s Glimmer trainer in Basalt](https://github.com/maplepaladin73/basalt/tree/37a5470e2072c924c0f6e16343349915bcbd65a9/training/loop_glimmer). The contribution here is the gfx1151 integration, the training experiments against the original packed Meta checkpoint and the measured comparisons.
