# Goldcrest

**Local inference for AMD Strix Halo** · Linux x86-64 · ROCm / HIP · Radeon 8060S (`gfx1151`)

<a href="https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30"><img align="right" width="332" src="docs/goldcrest-strix-halo-2026.12.5.png" alt="Qwen4 Q8_0 on AMD Strix Halo. Goldcrest 3,577 tok/s and Strata 2,135 tok/s. Expert error fell from 1.223% to 0.052% against our previous kernel."></a>

**Qwen4 Q8_0 · ≈3,600 tok/s prefill on one Strix Halo**

[Goldcrest 2026.12.5](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) read 32,768 tokens in **9.16 seconds** on a Ryzen AI Max+ 395 with 128 GB. We measured **3,577 tok/s** over six cold reads. Upstream Strata v0.2.45 managed **2,135 tok/s** over two earlier reads of the same input on the same machine.

We went after speed and got more accurate expert calculations too. Relative RMS error against FP64 fell from 1.223% on our old kernel to 0.052%. [Check the numbers and the limits of the test](https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30).

I’m Leo Stehlik, the Skeptikal Techie. I work on Goldcrest with Francis Goldfinch, my AI coding agent. [Goldcrest continues Skeptikal Strata](HISTORY.md). Earlier builds remain available under their original names.

<br clear="right">

## Run a model

| Model | What to use | Linux download | Setup |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | Q8_0 backbone, BF16 per-layer embeddings, one pass | [2026.12.5](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) | [Install and verify](docs/QWEN4_GOLDCREST.md) |
| Muse Glimmer 1.5 30B | Original Meta INT4 weights, one pass or two with our [loop adapter](https://huggingface.co/skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter) | [2026.12.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.2) | [Install and serve](docs/GLIMMER_ORDER.md#install) |
| Qwen3.8 Flash-Next | UD-Q4_K_XL with Alexey Fateev’s two-pass adapter | [Qwen R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) | [Flash-Next T2](docs/SKEPTIKAL_TECHIE.md#flash-next-t2) |

Get the model weights separately. Each guide lists its dependencies and checksum steps. For these builds use the model guides above. The inherited Strata desktop installers and automatic updater point to upstream Strata.

## What we measured

**[Qwen4 decode work in source](docs/QWEN4_DECODE.md)** sped up ordinary decoding by 3.27%, MTP by 4.49% and DFlash-2 by 4.87% on six prompts in both launch orders. All 36 replies matched the release token for token within each mode. The 2026.12.5 download stays unchanged.

**What changed on Qwen4?** Our own previous release took 16.50 seconds in the six-read rerun. Goldcrest saved 7.34 seconds per read. All 367 generated IDs on 71 test requests matched the earlier build. First-token scores changed on 17 requests. [See the timing and output checks](docs/bench-results/2026-12-30-goldcrest-qwen4).

**I trained a Glimmer loop adapter here and on a rented H100.** The H100 took 7m12s. Tiercel took 1h37m30s. I released the one trained on Tiercel. [Why we picked it](https://github.com/LeoStehlik/skeptikal-strata/discussions/1) · [Replay the experiment](docs/GLIMMER_T2.md#run-the-experiment) · [Where the second pass helped and where it cost time](docs/GLIMMER_T2.md)

**Check the numbers without a GPU.** These commands verify the saved measurements from the repository root using the Python standard library.

```sh
git clone https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_goldcrest.py
python3 -ISB tools/tiercel/glimmer_t2_report.py
```

## How does it work?

Goldcrest runs the model, processes the prompt, reuses matching work and generates tokens. Your client chooses what goes into the next prompt. The [HIP build profiles](tools/tiercel/), [Qwen4 prefill implementation](docs/QWEN4_PREFILL.md#native-worker-settings) and [Glimmer attention tests](docs/GLIMMER_ORDER.md#check-the-numerical-behaviour) are good places to start reading the code.

## Work with us

[Report a problem](https://github.com/LeoStehlik/goldcrest/issues/new/choose) · [Share measurements](https://github.com/LeoStehlik/goldcrest/discussions) · [Contribute](.github/CONTRIBUTING.md) · [Cite Goldcrest](CITATION.cff)

Goldcrest is an independent project derived from [Niko Veit’s Strata](https://github.com/Niko1221/Strata). We retain the original [MIT licence](LICENSE), [third-party notices](notices/) and [Git history](HISTORY.md). See the [credits](CITATION.cff) for the Glimmer extension, training code and other work we used.
