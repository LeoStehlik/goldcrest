# Goldcrest

**Local inference for AMD Strix Halo** · Linux x86-64 · ROCm / HIP · Radeon 8060S (`gfx1151`)

**[Goldcrest 2026.12.6 for Qwen4](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) · 90.17 tok/s decode**

On one Ryzen AI Max+ 395 with 128 GB, Qwen4-35B-A3B Q8_0 generated 512 tokens for each of six prose and code prompts. We timed all 3,066 gaps between tokens. The two shortest prompts alone reached 95.78 tok/s. All 3,072 generated token IDs matched ordinary decoding with 2026.12.5.

Use [`--dflash2 PACK`](docs/QWEN4_DECODE.md#choose-the-draft-mode) for the measured setup. You supply the draft weights separately. The default still uses MTP at depth three. [Compare MTP, answer checks and prompt reading times](docs/QWEN4_DECODE.md#what-do-the-numbers-mean).

I’m Leo Stehlik, the Skeptikal Techie. I work on Goldcrest with Francis Goldfinch, my AI coding agent. [Goldcrest continues Skeptikal Strata](HISTORY.md). Earlier builds remain available under their original names.

## Run a model

| Model | What to use | Linux download | Setup |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | Q8_0 backbone, BF16 per-layer embeddings, one pass | [2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) | [Install and verify](docs/QWEN4_DECODE.md) |
| Muse Glimmer 1.5 30B | Original Meta INT4 weights, one pass or two with our [loop adapter](https://huggingface.co/skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter) | [2026.12.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.2) | [Install and serve](docs/GLIMMER_ORDER.md#install) |
| Qwen3.8 Flash-Next | UD-Q4_K_XL with Alexey Fateev’s two-pass adapter | [Qwen R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) | [Flash-Next T2](docs/SKEPTIKAL_TECHIE.md#flash-next-t2) |

Get the model weights separately. Each guide lists its dependencies and checksum steps. For these builds use the model guides above. The inherited Strata desktop installers and automatic updater point to upstream Strata.

## What we measured

**[What changes with DFlash2?](docs/QWEN4_DECODE.md#how-it-works)** The draft model proposes several continuations. The Q8_0 target checks a tree of up to eight rows at once and chooses from its full vocabulary. The worker adjusts the tree as it learns which proposals the target accepts. [Check the per-prompt numbers](docs/bench-results/2026-12-31-goldcrest-release/).

<a href="https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30"><img align="right" width="332" src="docs/goldcrest-strix-halo-2026.12.5.png" alt="Qwen4 Q8_0 on AMD Strix Halo. Goldcrest 3,577 tok/s and Strata 2,135 tok/s. Expert error fell from 1.223% to 0.052% against our previous kernel."></a>

**[Qwen4 prefill in 2026.12.5](docs/QWEN4_GOLDCREST.md)** averaged 9.16 seconds to read 32,768 tokens on the same machine, or 3,577 tok/s. Our previous release, 2026.12.4, took 16.50 seconds. Relative RMS error in the expert calculation fell from 1.223% to 0.052% against FP64. First-token scores changed on 17 of 71 requests. All 367 generated IDs matched. [Check the numbers and the limits of the test](https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30).

<br clear="right">

**I trained a Glimmer loop adapter here and on a rented H100.** The H100 took 7m12s. Tiercel took 1h37m30s. I released the one trained on Tiercel. [Why we picked it](https://github.com/LeoStehlik/skeptikal-strata/discussions/1) · [Replay the experiment](docs/GLIMMER_T2.md#run-the-experiment) · [Where the second pass helped and where it cost time](docs/GLIMMER_T2.md)

**Check the numbers without a GPU.** These commands verify the saved measurements from the repository root using the Python standard library.

```sh
git clone https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_decode.py
python3 -ISB tools/tiercel/qwen4_goldcrest.py
python3 -ISB tools/tiercel/glimmer_t2_report.py
```

## How does it work?

Goldcrest runs the model, processes the prompt, reuses matching work and generates tokens. Your client chooses what goes into the next prompt. The [HIP build profiles](tools/tiercel/), [Qwen4 prefill implementation](docs/QWEN4_PREFILL.md#native-worker-settings) and [Glimmer attention tests](docs/GLIMMER_ORDER.md#check-the-numerical-behaviour) are good places to start reading the code.

## Work with us

[Report a problem](https://github.com/LeoStehlik/goldcrest/issues/new/choose) · [Share measurements](https://github.com/LeoStehlik/goldcrest/discussions) · [Contribute](.github/CONTRIBUTING.md) · [Cite Goldcrest](CITATION.cff)

Goldcrest is an independent project derived from [Niko Veit’s Strata](https://github.com/Niko1221/Strata). We retain the original [MIT licence](LICENSE), [third-party notices](notices/) and [Git history](HISTORY.md). See the [credits](CITATION.cff) for the Glimmer extension, training code and other work we used.
