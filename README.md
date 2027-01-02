# Goldcrest

**Local inference for AMD Strix Halo** · Linux x86-64 · ROCm / HIP · Radeon 8060S (`gfx1151`)

**[Goldcrest v2027.1.2 · Qwen3.8 Flash-Next](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) · 43 tok/s decode on Strix Halo**

Qwen3.8 Flash-Next UD-Q4_K_XL with Alexey Fateev’s two-pass adapter averaged **43 generated tokens/s** across six prose and code prompts, **28% faster** than the previous R2.2 Flash-Next download. Prose averaged 32 tok/s and code 65 tok/s. All 6,144 generated tokens matched ordinary decoding on these runs.

[Install Flash-Next](docs/FLASH_NEXT_DECODE.md) and use `--fast-decode` for the measured path. Choose the [Qwen4 build](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) if you run Qwen4-35B-A3B. Each model uses a separate worker.

**[Goldcrest 2027.1.1 for Qwen4](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) · 101 tok/s decode on Strix Halo**

Qwen4-35B-A3B Q8_0 averaged **101 generated tokens/s** on one Ryzen AI Max+ 395 with 128 GB of unified memory. Across four runs of six prose and code prompts, all 12,288 generated token IDs matched ordinary decoding with 2026.12.5. We included every pause between output tokens. The full runs ranged from 99 to 105 tok/s.

Use [`--dflash2 PACK`](docs/QWEN4_SUSTAIN.md#choose-the-draft-mode) for the measured setup. The external draft pack from [v2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) still works. The download includes the new draft table. The default stays on MTP at depth three. [See the results and limitations](docs/QWEN4_SUSTAIN.md#what-we-measured) or [read the previous guide](docs/QWEN4_DECODE.md).

I’m Leo Stehlik, the Skeptikal Techie. I work on Goldcrest with Francis Goldfinch, my AI coding agent. [Goldcrest continues Skeptikal Strata](HISTORY.md). Earlier builds remain available under their original names.

## Run a model

| Model | What to use | Linux download | Setup |
| --- | --- | --- | --- |
| Qwen3.8 Flash-Next | UD-Q4_K_XL with Alexey Fateev’s two-pass adapter | [v2027.1.2](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) | [Install and verify](docs/FLASH_NEXT_DECODE.md) |
| Qwen4-35B-A3B | Q8_0 backbone, BF16 per-layer embeddings, one pass | [v2027.1.1](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) | [Install and verify](docs/QWEN4_SUSTAIN.md) · [Enable vision](docs/QWEN4_VISION.md) |
| Muse Glimmer 1.5 30B | Original Meta INT4 weights, one pass or two with our [loop adapter](https://huggingface.co/skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter) | [2026.12.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.2) | [Install and serve](docs/GLIMMER_ORDER.md#install) |

Get the model weights separately. Each guide lists its dependencies and checksum steps. For these builds use the model guides above. The inherited Strata desktop installers and automatic updater point to upstream Strata.

## What we measured

**[Flash-Next measurements](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02)** include the earlier worker, ordinary decoding, runs in both prompt orders and the checks on generated tokens. The draft screens the full vocabulary. The two-pass target checks each proposed token. [How it works](docs/FLASH_NEXT_DECODE.md#how-the-opt-in-changes-a-decode-step)

**[What changes with DFlash2?](docs/QWEN4_SUSTAIN.md#how-it-works)** A smaller representation of the output layer helps the drafter search more candidates. The Q8_0 target checks the proposals against its full vocabulary. The worker also reads weights ahead of time and keeps a short history of accepted recurrent updates. [See every prompt and timing](docs/bench-results/2027-01-01-goldcrest-sustain/).

<a href="https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30"><img align="right" width="332" src="docs/goldcrest-strix-halo-2026.12.5.png" alt="Qwen4 Q8_0 on AMD Strix Halo. Goldcrest 3,577 tok/s and Strata 2,135 tok/s. Expert error fell from 1.223% to 0.052% against our previous kernel."></a>

**[Qwen4 prefill in 2026.12.5](docs/QWEN4_GOLDCREST.md)** averaged 9.16 seconds to read 32,768 tokens on the same machine, or 3,577 tok/s. Our previous release, 2026.12.4, took 16.50 seconds. Relative RMS error in the expert calculation fell from 1.223% to 0.052% against FP64. First-token scores changed on 17 of 71 requests. All 367 generated IDs matched. [Check the numbers and the limits of the test](https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30).

<br clear="right">

**I trained a Glimmer loop adapter here and on a rented H100.** The H100 took 7m12s. Tiercel took 1h37m30s. I released the one trained on Tiercel. [Why we picked it](https://github.com/LeoStehlik/skeptikal-strata/discussions/1) · [Replay the experiment](docs/GLIMMER_T2.md#run-the-experiment) · [Where the second pass helped and where it cost time](docs/GLIMMER_T2.md)

**Check the numbers without a GPU.** These commands verify the saved measurements from the repository root using the Python standard library.

```sh
git clone https://github.com/LeoStehlik/goldcrest.git
cd goldcrest
python3 -ISB tools/tiercel/flash_next_results.py
python3 -ISB tools/tiercel/qwen4_decode.py
python3 -ISB tools/tiercel/qwen4_goldcrest.py
python3 -ISB tools/tiercel/glimmer_t2_report.py
```

## How does it work?

Goldcrest runs the model, processes the prompt, reuses matching work and generates tokens. Your client chooses what goes into the next prompt. The [HIP build profiles](tools/tiercel/), [Qwen4 prefill implementation](docs/QWEN4_PREFILL.md#native-worker-settings) and [Glimmer attention tests](docs/GLIMMER_ORDER.md#check-the-numerical-behaviour) are good places to start reading the code.

## Work with us

[Report a problem](https://github.com/LeoStehlik/goldcrest/issues/new/choose) · [Share measurements](https://github.com/LeoStehlik/goldcrest/discussions) · [Contribute](.github/CONTRIBUTING.md) · [Cite Goldcrest](CITATION.cff)

Goldcrest is an independent project derived from [Niko Veit’s Strata](https://github.com/Niko1221/Strata). We retain the original [MIT licence](LICENSE), [third-party notices](notices/) and [Git history](HISTORY.md). See the [credits](CITATION.cff) for the Glimmer extension, training code and other work we used.
