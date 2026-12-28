# Skeptikal Strata 2026.12.3 · Qwen4 prompt replay preview

A short append used to change the answer in seven of our 17 paired tests. The new worker matched all 17 reference sequences, all 141 generated IDs, every reported top-five trace and all 17 first-token score vectors. The reference is a fresh read by the earlier Qwen4 Q8_0 worker with BF16 PLE. Agreement measures consistency. Both workers can reproduce a wrong answer.

The preview launcher sets `STRATA_HALO_Q4_ORDERED=padded`. The engine computes the prefill cuts a fresh request would use. It records those cuts when saving a checkpoint and checks them before reuse. Within a 4,096-row prefill span it can also split the final segment on a 16-row boundary. Short tails retain the wider projection and scan paths. Padding affects independent projection scratch only. Attention and recurrent state count actual tokens.

## What it costs

| Qwen4 worker | Repeat matches | Median repeat prefill | Median fresh prefill | Combined primer and repeat prefill |
| --- | ---: | ---: | ---: | ---: |
| R2 worker | 10/17 | 157.4 ms | 980.3 ms | 20.88 s |
| 2026.12.3 | 17/17 | 148.9 ms | 1,190.0 ms | 24.83 s |

These are single runs with first-score capture on a Radeon 8060S. Fourteen repeat requests reused a prefix. Three changed the turn boundary and needed full reads. The total rose about 19% despite the lower repeat median. The target of 100 ms remains open. The independent run without score capture measured 149.3 ms and matched all 17 ID sequences and reported traces.

With a 262,144-token context limit, 8 GiB parking budget, four parked slots and automatic expert cache sizing, six alternating returns also matched. Five hits had a median of 204.6 ms. One changed turn took 818.6 ms. The prompts were short. We did not test a 262K prompt. These are worker prefill timings, excluding generation, client queues and network latency.

The narrower split requires a final segment of at least 512 rows, prefill size 4,096 and at most 4,096 rows before the final token. Longer text falls back to conservative cut checks, which can make a changed history expensive. Caching padded Q8 projections can use up to 6 GiB with a 20 GiB free-memory guard. This is separate from the RAM conversation budget. The replay policy excludes image requests, pinned prefixes, batching, SSD spill, automatic prefill and multi-GPU requests. It adds no session store.

## Install on Linux x86-64, gfx1151

1. Download the [Qwen4 archive and SHA256SUMS](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) into a clean directory. Keep an existing working installation intact.
2. Check both layers of checksums and verify the worker identity.

```bash
sha256sum --strict -c SHA256SUMS
pkg=skeptikal-strata-v2026.12.3-gfx1151-qwen4-q8-bf16
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
```

3. Use your existing compatible ROCm runtime and prepared Qwen4 files. For a first installation follow the [runtime](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/SKEPTIKAL_TECHIE.md#runtime) and [Q8_0 plus BF16 preparation](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) steps inside this archive. Weights and ROCm libraries are separate. Point RUNTIME at the library directory containing the tuning file.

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

## Reproduce

From the [source tag](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.3) run `python3 -ISB tools/tiercel/qwen4_preview.py` for the saved release comparisons. See the [fixtures and lab controls](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.3/docs/bench-results/2026-12-28-qwen4-order) for the exact scenarios. The lab patch records development history. The tagged engine already includes the release implementation.

With the [HIP build prerequisites](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/SKEPTIKAL_TECHIE.md) installed, use `bash tools/tiercel/build-pinned.sh qwen4-order build-order`. The release manifest pins the engine separately from Control. The packager accepts only the measured worker digest.
