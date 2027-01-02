# Goldcrest

Goldcrest is the independent successor to Skeptikal Strata for Linux on AMD Strix Halo (`gfx1151`). Read the [model table](README.md#run-a-model) and [repository history](HISTORY.md) first. Use the model-specific setup instructions for Tiercel builds. The desktop installer, generic updater and other upstream release tools still target Strata.

Changes to the project name leave historical commands, file names, environment variables, service names, test evidence and download URLs intact. Cite the tested tag, hardware and model for any result. Keep the upstream notices and the references in [CITATION.cff](CITATION.cff).

For [Goldcrest v2027.1.2 · Qwen3.8 Flash-Next](docs/FLASH_NEXT_DECODE.md), use the `flash-next-decode` build target and `tools/tiercel/package-flash-next.sh`. The archive uses `--fast-decode` to opt in. Keep Qwen4 on the separate `v2027.1.1` download. Include the model in the release title and filename. Check `start.py --version` and both launch modes. Compare against both ordinary decoding and the published Flash-Next worker on the same six prompts before claiming a speed gain.

For [Goldcrest Qwen4 2027.1.1](docs/QWEN4_SUSTAIN.md), build `qwen4-decode` and supply the verified projection as the third argument of `tools/tiercel/package-goldcrest.sh`. Run `python3 -ISB tools/tiercel/qwen4_sustain.py --package DIR` on the extracted archive and check the API. Keep MTP as the default. Report the full mix, both prompt orders and all stalls. Use whole numbers for performance figures in graphics and announcements and retain exact measurements in the evidence.

On the `v2026.12.6` tag, for [Goldcrest Qwen4 2026.12.6](docs/QWEN4_DECODE.md), use the `qwen4-decode` build target and `tools/tiercel/package-goldcrest.sh`. Run `python3 -ISB tools/tiercel/qwen4_decode.py --package DIR` against the extracted archive and check the API. Keep MTP as the default. Verify both modes and keep the short pair, full six prompts, cold reads and limitations separate.

On the `v2026.12.5` tag, for [Goldcrest Qwen4 2026.12.5](docs/QWEN4_GOLDCREST.md), use the `qwen4-wide` build target and `tools/tiercel/package-goldcrest.sh`. Run `python3 -ISB tools/tiercel/qwen4_goldcrest.py --package DIR` against the unpacked archive. Keep the 4K fallback, score differences and measured 32K timings visible.

For [Qwen4 2026.12.4](docs/QWEN4_PREFILL.md), use the `qwen4-prefill` build target and `tools/tiercel/package-prefill.sh`. Run `python3 -ISB tools/tiercel/qwen4_prefill.py --package DIR` against the extracted release. Keep ordered replay enabled when comparing the three prefill modes.

For [Qwen4 2026.12.3](docs/QWEN4_ORDER.md), use the qwen4-order build target, verify with `python3 -ISB tools/tiercel/qwen4_preview.py` and package with `bash tools/tiercel/package-order.sh build-order/out/strata NEW_OUTPUT_DIR`. The R2.2 release remains available.

OpenClaw and all other agents are welcome. PRs from agents are welcome too.
Just make sure your agent knows what he's doing.

Send Goldcrest changes to `main` in [LeoStehlik/goldcrest](https://github.com/LeoStehlik/goldcrest). The [Skeptikal Strata archive](https://github.com/LeoStehlik/skeptikal-strata) holds the original downloads.

> If the founder forgets the name of the project, please assist him. 😂🦅

For [Glimmer 2026.12.2](docs/GLIMMER_ORDER.md), test both staged gfx1151 workers with no order override. Text defaults to `whole`. Use `--attention-order auto` to check the previous order. Single-pass vision and prompt lookup retain `auto`. Run `python3 -ISB docs/bench-results/2026-12-27-glimmer-ordered-attention/audit.py` for the offline evidence. Run `tools/tiercel/glimmer_order_check.py` for the live numerical check. Check the reuse counts along with the tokens. A full reread can conceal an incorrect cached answer.

For source comparisons, build the separate diagnostic worker and run the [rejection and history tests](docs/bench-results/2026-12-27-glimmer-ordered-attention/REPRODUCE.md#inspect-each-committed-row). Then run `python3 -ISB tools/tiercel/glimmer_order_compare.py "$scratch/proof"` in the checkout. Add `--long` after the optional 100K test. The reference captures the first candidate’s greedy outputs, committed state and draft schedule. The comparator ignores elapsed time. Treat a mismatch as a reason to inspect the first changed case. It cannot grade a different answer. Keep `lab/private` local.

For [Skeptikal Strata 2026.12.1](docs/GLIMMER_T2.md), check the two-pass runtime with `python3 -ISB tools/tiercel/glimmer_loop_check.py --adapter "$T2"` and `python3 -ISB tools/tiercel/glimmer_t2_report.py`. The release includes the R5.3 single-pass worker and an opt-in Glimmer loop worker. Use `vYEAR.MONTH.SEQUENCE` for new tags across all models. Keep historical release names intact.

For the **Skeptikal Strata gfx1151 releases**, start with [maintenance and verification](docs/STRIX_MAINTENANCE.md), [the Qwen profiles](docs/SKEPTIKAL_TECHIE.md) or [Muse Glimmer 1.5](docs/MUSE_GLIMMER.md). [Qwen R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) has separate Qwen4 and two-pass Flash-Next workers. [Glimmer R5.3](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.3) ships one native W4A8 worker. Use R5.1 in a separate directory for historical mixed comparisons. Keep edit checkpoints out of release builds. Run `python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only` in each unpacked folder. After installing its Python requirements run `python3 -IB tools/tiercel/api_check.py`. Glimmer also has `python3 -ISB tools/tiercel/glimmer_report.py --package`. The installer and catalog guidance below describes upstream.

For [Qwen R2](docs/QWEN_R2.md), use a fresh state directory with the corrected Flash-Next head layout. Run `python3 tools/tiercel/qwen_r2_report.py` to check the evidence. Add `--archives DIR` only for the two original R2 downloads.

[Glimmer R5](docs/bench-results/2026-12-22-glimmer-r5-gfx1151/README.md) keeps the Gufo pin and packed global KV from the [R4 baseline](docs/bench-results/2026-12-21-glimmer-r4-gfx1151/README.md). Keep the 256-key reduction and lookup-off settings for release comparisons. Verify [native precision](docs/bench-results/2026-12-25-glimmer-r52-gfx1151/README.md) with the archived R5.1 native digest and paired question records. Distinguish source changes from published binaries.

## Inherited Strata base

Version 0.2.34, engine 0.1.84. These numbers identify the upstream base for the inherited installer and its release manifest. Use [the archived instructions](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/AGENTS.md) for the corresponding upstream apps. Use the guides above for our Linux workers.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset, and where the toolkit is there the engine
  builds without the Qwen4 shape (cmake-metal on macOS, cuda-compile, hip-compile: a change to shared engine code must build in them). A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
