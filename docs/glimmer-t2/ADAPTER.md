# Skeptikal Strata 2026.12.1 · Glimmer 1.5 Two-Pass Loop Adapter Preview

[Matching runtime](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1) · [Install and compare](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.1/docs/GLIMMER_T2.md) · [Report your results](https://github.com/LeoStehlik/skeptikal-strata/discussions/categories/show-and-tell)

This directory contains a learned second pass for [Meta’s Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf). Keep the original three text weight shards and the optional official draft assistant in their own directories. The adapter needs a separate loop-enabled Linux worker for AMD gfx1151. Ordinary Strata and generic LoRA loaders cannot apply this file.

## What you have

| File | Purpose |
| --- | --- |
| `adapter.safetensors` | 32,077,312 trained FP32 values in 494 tensors, 128,364,592 bytes including the header |
| `adapter.json` | Version 3 geometry, rank-32 entry and mixers, layers 18 to 33 repeated once |
| `ADAPTER.json` | The run name, update, hashes, selection score, trainer settings and matching worker |
| `SHA256SUMS` | Integrity check for this directory |
| `LICENSE`, `USAGE_POLICY.md`, `LICENSE.basalt` | Meta model notices and attribution to the Basalt project |

The 68 attention visits reuse 52 sets of frozen weights. Each visit has its own KV state. The extra computation runs on every prompt token and every generated token. The optional draft assistant accelerates generation. It cannot remove the extra prefill work.

## Check and use

Run `sha256sum --quiet --check SHA256SUMS` here. In the runtime directory run the following, supplying the real paths.

```bash
python3 -ISB tools/tiercel/glimmer_loop_check.py \
  --adapter /path/to/this/directory --model /path/to/INT4
```

Follow `docs/GLIMMER_T2.md` in the runtime package. Pass the file `adapter.safetensors` to `--loop-adapter` and keep `adapter.json` beside it. Leave the stock service untouched. No conversion, network registration or model merge is needed.

## How to interpret the experiment

Training used generated examples with programmatically checked answers. We optimised the answer suffix and added a KL penalty against a single pass of the frozen target. Every update accumulated four examples. The configured run length in `training_recipe` counts optimiser updates. Multiply the selected update by four for the number of training examples that particular export saw.

The preview measurements apply specifically to the adapter whose SHA-256 starts with `1e30a760d3b4`. That is update 150 of a 225-update run on the 8060S. This checkpoint had seen 600 examples. We selected it on the 20 development records before the independent comparisons. It predicted every target on those records in the BF16 training reference. On the native worker it predicted 906 of 907 target tokens, with 19 of 20 sequences entirely correct.

The selection score records next-token predictions given the correct prefix. It can substantially overstate unaided generation accuracy. The test that matters is a fresh problem checked against an independent answer or executable tests. The reported immediate mode forces a final-answer header. Choosing a lower reasoning effort through the standard API permits reasoning and gives a different test.

Use this sidecar for independent evaluation on text. Check results before acting on them. Two passes can introduce errors on questions stock handles correctly and can cost more wall time. Performance on short, artificial problems says little about extended coding, changing tool definitions, dialogue or long documents. We have no evidence for applying it to other base revisions, vision, or other quantisations.

## Prior work and scope

Jesús Gulfo’s [Basalt trainer](https://github.com/maplepaladin73/basalt/tree/37a5470e2072c924c0f6e16343349915bcbd65a9/training/loop_glimmer) and [earlier loop experiments](https://github.com/maplepaladin73/basalt/blob/37a5470e2072c924c0f6e16343349915bcbd65a9/tools/bench_loop/README.md#L60) established important prior art. There is also [a separate T2 adapter for a modified GGUF model](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF/blob/1715580b12eccd229a19d7e04f71c82d6aa51b81/README.md). Those checkpoints are not included here. This experiment evaluates a newly trained sidecar on the original packed INT4 base using Skeptikal Strata’s native W4A8 path.
