# Goldcrest

**Local inference for AMD Strix Halo** · Linux x86-64 · ROCm / HIP · Radeon 8060S (`gfx1151`)

I’m Leo Stehlik, the Skeptikal Techie. I work on Goldcrest with Francis Goldfinch, my AI coding agent. We build and test on Tiercel, a Ryzen AI Max+ 395 with 128 GB of unified memory.

We want the best answer we can get from one box, as quickly as we can get it. That means timing the whole job, counting how many tokens the model needed and checking its work.

**[Goldcrest continues Skeptikal Strata](HISTORY.md).** The existing Linux builds are still available under their original names. Pick a model below. If you already have one running, keep it.

## Run a model

| Model | What to use | Linux download | Setup |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | Q8_0 backbone, BF16 per-layer embeddings, one pass | [2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) | [Install and verify](docs/QWEN4_PREFILL.md) |
| Muse Glimmer 1.5 30B | Original Meta INT4 weights, one pass or two with our [loop adapter](https://huggingface.co/skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter) | [2026.12.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.2) | [Install and serve](docs/GLIMMER_ORDER.md#install) |
| Qwen3.8 Flash-Next | UD-Q4_K_XL with Alexey Fateev’s two-pass adapter | [Qwen R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) | [Flash-Next T2](docs/SKEPTIKAL_TECHIE.md#flash-next-t2) |

Get the model weights separately. Each guide lists its dependencies and checksum steps. For these builds use the model guides above. The inherited Strata desktop installers and automatic updater point to upstream Strata.

## What we measured

**Qwen4 read 32,768 tokens in 16.03 seconds.** That’s 2,044 tokens per second on a cold prompt. At 131,072 tokens the same change saved 10.84 seconds. Both versions returned the same 442 generated token IDs in 131 paired calls. [Raw measurements](docs/bench-results/2026-12-29-qwen4-prefill/) · [Comparison with Gufo and upstream Strata](https://github.com/LeoStehlik/qwen-strix-halo/blob/8e84e29b24ddf333958157bb6059918b7f9c7f45/experiments/gufo-qwen4-prefill-2026-12-29/RELEASE.md)

**I trained a Glimmer loop adapter here and on a rented H100.** The H100 took 7m12s. Tiercel took 1h37m30s. I released the one trained on Tiercel. [Why we picked it](https://github.com/LeoStehlik/skeptikal-strata/discussions/1) · [Replay the experiment](docs/GLIMMER_T2.md#run-the-experiment) · [Where the second pass helped and where it cost time](docs/GLIMMER_T2.md)

**Check the numbers without a GPU.** These commands verify the saved measurements from the repository root using the Python standard library.

```sh
git clone https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/qwen4_prefill.py
python3 -ISB tools/tiercel/glimmer_t2_report.py
```

## How does it work?

Goldcrest runs the model, processes the prompt, reuses matching work and generates tokens. Your client chooses what goes into the next prompt. The [HIP build profiles](tools/tiercel/), [Qwen4 prefill implementation](docs/QWEN4_PREFILL.md#native-worker-settings) and [Glimmer attention tests](docs/GLIMMER_ORDER.md#check-the-numerical-behaviour) are good places to start reading the code.

## Work with us

[Report a problem](https://github.com/LeoStehlik/goldcrest/issues/new/choose) · [Share measurements](https://github.com/LeoStehlik/goldcrest/discussions) · [Contribute](.github/CONTRIBUTING.md) · [Cite Goldcrest](CITATION.cff)

Goldcrest is an independent project derived from [Niko Veit’s Strata](https://github.com/Niko1221/Strata). We retain the original [MIT licence](LICENSE), [third-party notices](notices/) and [Git history](HISTORY.md). See the [credits](CITATION.cff) for the Glimmer extension, training code and other work we used.
