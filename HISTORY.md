# From Skeptikal Strata to Goldcrest

On 29 December 2026 we moved development to [LeoStehlik/goldcrest](https://github.com/LeoStehlik/goldcrest). The name comes from the goldcrest, *Regulus regulus*. Tiercel is the machine we test on.

The source descends from [Niko Veit’s Strata](https://github.com/Niko1221/Strata). Skeptikal Strata focused on AMD Strix Halo. Goldcrest continues that work independently. We review upstream changes individually and test the ones we bring across on our hardware.

On 30 December 2026 we released [Goldcrest 2026.12.5 for Qwen4](docs/QWEN4_GOLDCREST.md). It is the first binary release from this repository. The name changed. The version sequence continues.

On 31 December 2026 [Goldcrest 2026.12.6](docs/QWEN4_DECODE.md) added an optional DFlash2 pack for Qwen4. The six-prompt decode run reached 90.17 tok/s on one Strix Halo with 128 GB. The launcher still selects MTP by default. The [earlier five-kernel comparison](docs/QWEN4_DECODE_KERNELS.md) used 128 generated tokens per prompt and separate controls.

On 1 January 2027 [Goldcrest 2027.1.1](docs/QWEN4_SUSTAIN.md) reached 101 tok/s on the same mix across four DFlash2 runs. It keeps the Q8_0 target, adds a projected shortlist for proposals and changes the layout of resident expert weights in memory. All 112 quality answers matched ordinary 2026.12.5, including its mistakes.

On 2 January 2027 [Goldcrest v2027.1.2 for Qwen3.8 Flash-Next](docs/FLASH_NEXT_DECODE.md) introduced `--fast-decode` for the two-pass UD-Q4_K_XL worker. [Qwen4 uses v2027.1.1](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1). Each download runs the model named in its filename. Check the [model table](README.md#run-a-model) when choosing a binary.

Tags use `vYEAR.MONTH.NUMBER`. The last number counts Goldcrest releases in that month across models. A model can keep its own current build when we publish one for another model. The release title, download, extracted folder and launcher identify the new build by its model. Older tags and downloads keep their names.

## If you already run Skeptikal Strata

Your existing installation can stay where it is. The move changes the project’s home. It leaves the model weights, executable names, service names, environment variables and published checksums alone. Earlier packages and their launchers still use `strata` and `STRATA_*`.

- [All 21 original releases](https://github.com/LeoStehlik/skeptikal-strata/releases) retain their downloads and checksums. The last of these is [Qwen4 2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4).
- [The previous README](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/README.md) lists the earlier benchmarks and setup instructions. [The Glimmer discussion](https://github.com/LeoStehlik/skeptikal-strata/discussions/1) records the adapter decision.
- Open [new issues](https://github.com/LeoStehlik/goldcrest/issues) and [discussions](https://github.com/LeoStehlik/goldcrest/discussions) here. Please include the model, exact build, settings and hardware.

## If you work on the source

`main` starts from [`df2be964`](https://github.com/LeoStehlik/goldcrest/commit/df2be964422154e92fc39b765070727326ba4300), the commit behind `v2026.12.4` on the old `skeptikal-techie/gfx1151` branch. We kept the original commit IDs and tags. Each old branch tip is available under `legacy/`. In particular, `legacy/main` preserves the old upstream-facing branch.

To keep your old checkout and inspect Goldcrest alongside it, add a second remote.

```sh
git remote add goldcrest https://github.com/LeoStehlik/goldcrest.git
git fetch goldcrest
git log --oneline v2026.12.4..goldcrest/main
```

For an exact historical build, check out its tag and follow that version’s instructions. GitHub’s automatically generated source archives contain the source tree. The original Linux binaries and manifests live on the [release pages](https://github.com/LeoStehlik/skeptikal-strata/releases).

## Credit

Goldcrest retains Strata’s MIT notice and source history. The [citation file](CITATION.cff) records the upstream base and related projects. The [model notices](notices/) and terms attached to separately downloaded weights still apply.

You can [support Niko’s work on Strata](https://github.com/Niko1221/Strata#support-strata) directly. Upstream maintains its own funding links and release infrastructure.
