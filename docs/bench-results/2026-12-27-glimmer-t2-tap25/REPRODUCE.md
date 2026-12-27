# Reproduce the Glimmer visit comparison

You can check the numbers [in this report](README.md) on any machine with Python 3.10 or later. No weights or third-party packages are needed for this part. From the repository root run

```bash
study=docs/bench-results/2026-12-27-glimmer-t2-tap25
(cd "$study" && sha256sum --quiet -c SHA256SUMS)
python3 -ISB "$study/audit.py" --systems docs/glimmer-t2/systems.json
```

The offline check recomputes the aggregates from the individual records. It compares all seven reference digests with `local1500` (the published T2 target with drafting off), checks identical fixed prefixes and verifies the state comparisons against the per-buffer hashes. The records contain counts, hashes, positions and timings. Recomputing element-wise differences, draft chains and token matches from scratch requires the GPU run below.

## What ran

One AMD Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), 128 GB unified memory, Ubuntu 26.04, ROCm 7.14.1, Python 3.12.16 and NumPy 2.5.3. We used the [v2026.12.1 release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1), Meta's [original packed INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf), its INT4 assistant and our update 150 adapter. The base projections used native W4A8 arithmetic. Adapter weights were FP32. We did no training.

| File | SHA-256 on this machine |
| --- | --- |
| Published stock worker | `6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791` |
| Published T2 and rebuilt visit 41 | `8e56e600fb9538fca57d3cab511cad6174bb6e9418b0931d560684ddcb65235b` |
| Visit 25 timing worker | `09577a2a1f03dfc590aa2683e4e51d2c2cd73c367ba2baf4231c4b6c9fa80972` |
| Diagnostic worker | `9adb5d004b64e77438ee43c0fb6069b60214ed323d5ccf58c13d305be4b08f36` |
| Prefill control, separate output quantisation | `2a3ceca6f5fdd8d36d26a1059cbd2fd0966ccedd872d586f634cddbd01753528` |
| Prefill control, separate quantisation and whole attention | `78c96b4230d9837e08f06c03efb8edf6adfb507107ace2feb6a554317a60ef15` |
| Adapter | `1e30a760d3b4937a623d75713c6cdb13f6b8e2b89d411e03d21c69abf12ea411` |

The [original plan](plan.txt) covers the tap, rejection and restore checks. A [separate plan](shape-plan.txt) records the follow-up triggered at 6,143 reused tokens. A [third control](attention-plan.txt) tests which part of the small-batch path can reproduce the difference. Both timing and diagnostic workers use one slot, temperature zero, 131,072 context, 2,048-row prefill chunks, DFlash-2 loaded, lookup off, a 4,096 MiB cache budget with four entries and GDSF enabled. Requests opt in to cache use individually. The 32 GiB free-memory floor and a 48,000 MiB launch check protect the test machine. No HTTP, chat harness or user data is involved.

## Run on a separate gfx1151 worker

Start from a full checkout of the fork containing the study, the release tag and commit `da0bdd2502ae83270b1314d207655244cebfbfae`. Follow the [release setup](../../GLIMMER_T2.md) to verify the two archives, weights and assistant first. Use a fresh Python 3.12 environment with the release's `terminal/requirements.txt` and NumPy. Set these **absolute** paths before starting.

| Variable | What it points to |
| --- | --- |
| `ROCM_PATH` | ROCm installation with the HIP compiler |
| `T2_PACKAGE` | Unpacked release runtime containing `bin/` |
| `MODELS` | Parent of `INT4/` and `INT4-assistant/` |
| `ADAPTER` | Released `adapter.safetensors` file |
| `MUSE_SOURCES` | Optional existing directory of pinned Gufo sources. CMake can fetch them into scratch. |

The build uses CMake and Ninja. It clones the pinned source into a new temporary directory. The one-line [first-visit change](first.patch) is reversed before the diagnostic build. The [instrumentation](probe.patch) and [buffer reader](taplab.hpp) live solely in that clone. We built all three workers again in a separate directory and obtained the same digests locally. Different toolchains can change binary hashes.

```bash
set -eu
umask 077
repo=$(git rev-parse --show-toplevel)
study=docs/bench-results/2026-12-27-glimmer-t2-tap25
scratch=$(mktemp -d)
cp -R "$repo/$study/." "$scratch/"
cd "$scratch"
export HIP_PATH="$ROCM_PATH" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TEST_OUT="$scratch/lab"
bash build.sh "$repo"
python3 -B make_long.py src
python3 -B bench.py
python3 -B measure.py 41 25
python3 -B reject.py 41 25
python3 -B state.py 41:6144 41:6143 41:6145 41:100088
python3 -B shape.py
python3 -B build_controls.py
python3 -B attention.py
python3 -B long_control.py
mv timing lab/
python3 -ISB audit.py --results lab --systems src/docs/glimmer-t2/systems.json
```

[bench.py](bench.py) opens a private pipe to each worker. The two timing builds have no trace hooks. Worker load and warm-up are outside the timed requests. Pooled decode rate is total generated tokens divided by total worker decode time. Mean wall time includes prompt processing and pipe I/O for the three requests. A hit at the output limit still contributes time and tokens.

[measure.py](measure.py) probes the drafter after the target selects the anchor. It ignores the proposals and advances with the target alone. Each hash includes the input and all emitted IDs through that anchor. Each matched length counts consecutive correct IDs **after** it, stopping at the first mismatch. Confidence is the first proposed token's score in Gufo's candidate walk. The 300 overlapping windows carry far less independent information than 300 separate prompts.

[reject.py](reject.py) selects the first suitable proposal chain with a correct middle token. It replaces that proposal before normal target verification. The reference worker commits one token at a time with drafting disabled. The second sample is taken after verifying the pending anchor, before its commit. The reader excludes speculative rows beyond that anchor.

[state.py](state.py) snapshots the live FP16 sliding rows in position order directly from GPU tiles, independently of the save/restore routines. Each target K or V row has 256 components and each sampled assistant row has 1,024. Score vectors contain 202,048 FP32 values. In these JSON files `bit_changes` counts **elements whose bit pattern changed**. Each affected element counts once. `first_row` and `last_row` are zero-based absolute token positions.

[shape.py](shape.py) tests the prompt split with the sidecar on and off, then checks the unmodified binaries. It needs both published executables and verifies their digests. The 52-layer control samples physical layers 25 and 41. Only the two-pass worker visits physical layer 25 twice. No comparisons between the two models' raw numerical values are required.

[build_controls.py](build_controls.py) makes two temporary copies of the diagnostic worker in the scratch build. It first turns off fused attention output quantisation. With that held off it routes all positive widths through the existing whole attention calculation. The script restores the two generated sources in a `finally` block and checks that rebuilding recovers the original diagnostic binary. It leaves CMake regeneration off in this disposable build directory. [attention.py](attention.py) requests only prefill. It checks the ordinary full read in each new process and compares both short tails with the raw buffers from [shape.py](shape.py). [long_control.py](long_control.py) uses the whole attention worker to repeat the complete switch back to 100,088 saved tokens with one edited row. It requests prefill only and compares to the original cold scores. No GPU calls are needed in the offline check.

Keep `lab/private/` and the worker logs local. They include raw scores, tensors and generated IDs. The [published records](records/) contain only reduced measurements. The [short fixtures](tasks.json) are synthetic input IDs. [make_long.py](make_long.py) regenerates the long fixture from pinned public source, then checks its hash before any test can use it.
