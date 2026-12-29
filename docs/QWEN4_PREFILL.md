# Skeptikal Strata 2026.12.4 · Qwen4 Q8_0 on AMD Strix Halo

Qwen4 read 32,768 tokens in **16.03 seconds** on a Ryzen AI Max+ 395. The previous release took 18.62 seconds. At 131,072 tokens the saving grew to **10.84 seconds**. The faster prefill runs by default.

| Cold prompt | 2026.12.3 tok/s | 2026.12.4 tok/s | 2026.12.4 time | Saved |
| ---: | ---: | ---: | ---: | ---: |
| 1,031 | 1,093.8 | 1,330.0 | 0.775 s | 0.167 s |
| 4,096 | 1,520.6 | 1,963.3 | 2.086 s | 0.607 s |
| 8,192 | 1,689.4 | 1,971.6 | 4.155 s | 0.694 s |
| 32,768 | 1,760.3 | **2,043.8** | 16.033 s | 2.583 s |
| 131,072 | 1,652.5 | **1,914.2** | 68.475 s | 10.842 s |

These are cold text prefills on one 128 GB gfx1151 host, two reads per length and build. Throughput is prompt tokens divided by mean prefill time. We kept the Q8_0 experts, BF16 PLE, one model pass and the 2026.12.3 ordered replay policy. Token generation, HTTP overhead, image processing and model load are outside these times.

[Download the Linux release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) · [Matched measurements](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.4/docs/bench-results/2026-12-29-qwen4-prefill) · [Full study with Gufo](https://github.com/LeoStehlik/qwen-strix-halo/tree/58b4877fbe9488784ad7685a02cee2aa548b43ee/experiments/gufo-qwen4-prefill-2026-12-29)

## Install on Linux x86-64, gfx1151

1. On a host with glibc 2.43, GLIBCXX_3.4.32 and OpenSSL 3, download the [Qwen4 archive and SHA256SUMS](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) into a clean directory. Keep an existing working installation intact.
2. Check both layers of checksums and verify the worker identity.

```bash
sha256sum --strict -c SHA256SUMS
pkg=skeptikal-strata-v2026.12.4-gfx1151-qwen4-q8-bf16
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

The text API listens on loopback port 8083, model `qwen4-35b-a3b-q8_0`. One slot, MTP depth 3, high reasoning, INT8 KV and the R2 RAM budget remain in place. The archive excludes the optional vision worker. Use `--replay cold` for the conservative schedule or `--replay off` for the earlier reuse policy. Explicit SSD persistence requires `--replay off`. Stop the service before changing modes. The launcher clears inherited engine switches.

## How to change the prefill path

Use one of these launcher options with the same model arguments. Stop the previous worker first. The stream count concerns GPU scheduling within one request. The server still runs one request at a time.

| Option | What runs |
| --- | --- |
| `--prefill-mode parallel` (default) | Q8 expert tiles, checked BF16 gates and an auxiliary HIP stream for independent projections |
| `--prefill-mode serial` | Both kernels with the auxiliary stream off. We measured 2,003 tok/s at 32K with this schedule. |
| `--prefill-mode reference` | All four new switches off. Retains the 2026.12.3 prefill path and ordered replay. |
| `--verify-gates` | Compare every eligible BF16 projection with rocBLAS. Use with parallel or serial to investigate a new runtime. |

The default path checks the first eligible call of each BF16 shape against rocBLAS. A mismatch selects the library result and disables the fast path for that shape. Other library versions and unsupported shapes can fall back. The auxiliary stream uses a 32 MiB workspace and about 16.5 MiB of projection scratch plus runtime state. To revert the entire installation, stop this worker and start the previous archive with its own launcher and state directory.

## Native worker settings

The launcher sets these in `BUILD.json`. A direct engine client can set them individually. Raw worker defaults are off.

| Variable | Packaged value | Function |
| --- | ---: | --- |
| `STRATA_HALO_Q4_EXPERT_WMMA` | 1 | Process supported Q8_0 expert groups in 128-row tiles |
| `STRATA_HALO_Q4_GATES` | 1 | Compare on first use per eligible shape. Use 2 for comparison on every call. |
| `STRATA_HALO_Q4_SIDE_Z` | 1 | Run the gated delta Z projection alongside QKV |
| `STRATA_HALO_Q4_SIDE_SHARED` | 1 | Overlap the shared expert with routed experts |

## Verify or rebuild

From the [source tag](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.4) run the following with a full Git checkout and the [HIP build prerequisites](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/docs/SKEPTIKAL_TECHIE.md).

```bash
python3 -ISB tools/tiercel/qwen4_prefill.py
python3 -ISB tools/tiercel/qwen4_prefill.py --package /path/to/unpacked-release
# Install the OpenSSL and liburing development packages before building.
bash tools/tiercel/build-pinned.sh qwen4-prefill build-prefill
```

The verifier recomputes the table from both runs and checks the recorded outputs. The optional package check ties the measured executable to the archive and checks its default settings. The engine is pinned at [f3d07177](https://github.com/LeoStehlik/skeptikal-strata/commit/f3d071772abba3b58db36adff8a9ef66e6768d8a). The control layer is built from the release tag. The packager accepts the measured executable only. Different toolchains may produce different bytes.

For a local liburing build, append `-DSTRATA_URING_INCLUDE=/absolute/include -DSTRATA_URING_LIBRARY=/absolute/lib/liburing.a` to the build command. We used ROCm 7.14.1 with rocBLAS `5.5.0.cd957402`. Use the same compiler, tuning data and dependency paths when comparing digests. The pinned helper preserves the relative build paths used by clang to name HIP compilation units. The output is available at `build-prefill/out/strata`.
