#!/usr/bin/env python3
"""Start a local Flash-Next T2 worker or replay the gfx1151 decode benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bench_decode as bench


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(path, spec, hash_all):
    if "canonical_sha256" in spec:
        # iq_pack writes the local GGUF path into compat-bf16.json. Check the
        # shard name, rounding mode and full tensor list across directories.
        data = json.loads(path.read_text(encoding="utf-8"))
        data["source"] = Path(data["source"]).name
        raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != spec["canonical_sha256"]:
            raise ValueError(f"{path} failed canonical SHA-256 verification")
        return
    # The current tokenizer export writes the default ignore_merges=false
    # explicitly. Accept only the two measured tokenizer.json files.
    if "with_ignore_merges_false" in spec and path.is_file() and path.stat().st_size != spec["bytes"]:
        spec = spec["with_ignore_merges_false"]
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"{path} is missing or has the wrong length")
    if (hash_all or spec["bytes"] < 1 << 30) and sha(path) != spec["sha256"]:
        raise ValueError(f"{path} failed SHA-256 verification")


def check_fast_worker(path):
    """Catch the wrong model or an older build before checking large shards."""
    if path.stat().st_size:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.find(b"Flash-Next T2 opt-in on gfx1151") >= 0:
                return
    raise ValueError("Use the flash-next-decode worker for Qwen3.8 Flash-Next")


def files(model, mode, projection, hash_all):
    if (mode == "fast") != bool(projection):
        raise ValueError("Supply the full projection only in fast mode")
    manifest = json.loads((HERE / "flash_next_files.json").read_text(encoding="utf-8"))
    paths = {}
    for key, spec in manifest.items():
        if key == "projection":
            if mode != "fast":
                continue
            path = projection
        elif key.startswith("control/"):
            if key.endswith("draft_vocab.bin") and mode != "stock":
                continue
            path = ROOT / "terminal/data" / key.split("/")[1]
        elif key.startswith("dflash2/") and mode == "ordinary":
            continue
        else:
            path = model / key
        validate(path, spec, hash_all)
        paths[key] = path.absolute()
    return paths


def launch(mode, paths, hip, run, mmap_only=False, all_experts=False):
    """Replicate the resolved text worker. Restrict changes to this subprocess."""
    profile = json.loads((HERE / "release/flash-next-t2.json").read_text(encoding="utf-8"))
    data = paths["pack/index.txt"].parent
    arg = ["--serve", "--pack", str(data),
           "--native", str(paths["UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"]),
           "--expert-profile", str(paths["control/expert-profile.bin"]), "--expert-cache", "24576" if all_experts else "auto",
           "--prefill", "16384", "--max-context", "262144", "--kv", "int8", "--ple-io", "mmap",
           "--kv-resident", "0", "--vision", "--vram-reserve-mib", "700", "--mmap-experts",
           "--no-prefill-borrow", "--tail-role-token", "846",
           "--loop-adapter", str(paths["adapter/ckpt_final.safetensors"]), "--loop-passes", "2"]
    env = {k: os.environ[k] for k in ("USER", "LOGNAME", "HOME", "PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update(profile["launch"]["env"])
    env.update(LD_LIBRARY_PATH=str(hip), STRATA_INSTALL_DIR=str(run), STRATA_NO_HANDOVER="1",
               STRATA_MANIFEST=str(run / "manifest.json"), STRATA_SESSION_TOKENIZER_DIR=str(data / "tokenizer"),
               STRATA_SPEC_TRACE="trace", STRATA_DRAFT_LOG="1", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    if mode != "ordinary":
        arg += ["--spec", "8", "--draft", "dflash2", "--draft-model",
                str(paths["dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"]), "--draft-fallback", "none"]
        if mode == "fast":
            env.update(GOLDCREST_FLASH_T2="1", STRATA_DF2_HEAD="native",
                       GOLDCREST_FLASH_PROJECTION=str(paths["projection"]))
        elif mode == "stock":
            arg += ["--mtp-draft-vocab", str(paths["control/draft_vocab.bin"]), "--draft-conf", "0.35"]
        else:
            raise ValueError("Unknown draft mode")
    arg += ["--conversation-cache-mib", "0", "--conversation-spill-mib", "0"]
    if mode == "ordinary":
        arg += ["--spec", "8", "--suffix-draft", "0", "--lookup-max-t", "0"]
    if not mmap_only:
        arg.append("--ssd-experts")
    return arg, env


def require_mode(log, mode, all_experts=False):
    if all_experts and "expert cache 24576 slots," not in log:
        raise ValueError("Did not load all 24576 experts. See engine.log")
    draft = "DFlash2 drafter on" in log
    enabled = "Goldcrest: Flash-Next T2 on gfx1151" in log
    screen = "Goldcrest: Flash-Next T2 rank-256 draft" in log
    adaptive = "Goldcrest: Flash-Next T2 adaptive width for greedy requests" in log
    if draft != (mode != "ordinary") or any(present != (mode == "fast") for present in (enabled, screen, adaptive)):
        raise ValueError("Worker did not enter the requested mode. See engine.log")
    if "vheads=tiled" not in log or "T=2 core=[16,32)" not in log:
        raise ValueError("Unexpected loop adapter. See engine.log")


def measure(command, env, run, mode, cases, all_experts=False):
    gaps = []
    log = run / "engine.log"
    with log.open("xb") as err, (run / "timing.jsonl").open("x", encoding="utf-8") as output:
        worker = subprocess.Popen(command, cwd=run, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=err, bufsize=65536)
        try:
            while bench.line(worker)[0][0] != "READY":
                pass
            require_mode(log.read_text(encoding="utf-8", errors="replace"), mode, all_experts)
            for name, ids in [("warmup", bench.WARMUP), *cases]:
                cap = 16 if name == "warmup" else 512
                row = bench.request(worker, name, ids, cap)
                if row["output_tokens"] != cap:
                    raise ValueError(f"Short answer for {name}. Inspect timing before comparing")
                if name != "warmup":
                    gaps.extend(row["gaps_ns"])
                    print(json.dumps(row, separators=(",", ":")), file=output, flush=True)
                    print(name, row["output_hash"], flush=True)
                bench.request(worker, "separator", [111, 21, 32, 14], 1)
            worker.stdin.write(b"QUIT\n")
            worker.stdin.flush()
            if worker.wait(timeout=45):
                raise RuntimeError("Worker failed while exiting")
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            worker.stdin.close()
            worker.stdout.close()
    if not gaps or sum(gaps) <= 0:
        raise ValueError("Empty measurement")
    print(f"{len(gaps)} decode intervals, {len(gaps) * 1e9 / sum(gaps):.6f} tok/s")


def stdio(worker, run, args, env):
    """Use the native engine protocol. Never send launcher output to its caller."""
    # Unlike a benchmark, no supervisor reads the worker's startup log in
    # this mode. Reject stock binaries, which ignore the opt-in environment.
    child = dict(env)
    for name in ("STRATA_SPEC_TRACE", "STRATA_DRAFT_LOG"):
        child.pop(name, None)
    supported = subprocess.run([worker, "--help"], cwd=run.parent, env=child, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=True)
    if b"Flash-Next T2 opt-in on gfx1151" not in supported.stdout:
        raise ValueError("Use the flash-next-decode build for --stdio")
    run.mkdir(mode=0o700)
    os.chdir(run)
    os.execve(worker, [worker, *args], child)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--worker", type=Path, required=True, help="path to the standalone strata binary")
    parser.add_argument("--model", type=Path, required=True, help="directory with UD-Q4_K_XL, adapter, pack and dflash2")
    parser.add_argument("--hip", type=Path, required=True, help="HIP runtime library directory")
    parser.add_argument("--inputs", type=Path, help="pinned Strix speed prompts for --output or --check")
    parser.add_argument("--mode", choices=("ordinary", "stock", "fast"), required=True)
    parser.add_argument("--projection", type=Path, help="verified 248320-row table for fast mode")
    parser.add_argument("--all-experts", action="store_true",
                        help="request 24576 cache slots explicitly for the equal-residency control on a free 128 GB host")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--mmap-only", action="store_true", help="omit the shared --ssd-experts loading hint")
    parser.add_argument("--hash-all", action="store_true", help="also read and verify the large weight files")
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--output", type=Path, help="new directory for one worker and prompt order")
    out.add_argument("--check", action="store_true", help="check the files without starting the worker")
    out.add_argument("--stdio", type=Path, metavar="NEW_DIR",
                     help="run the fast worker on standard input and output in a fresh directory, without traces")
    args = parser.parse_args()
    if args.stdio and (args.mode != "fast" or args.inputs or args.reverse or args.all_experts):
        parser.error("--stdio needs fast mode, automatic expert capacity and no benchmark options")
    if args.output and not args.inputs:
        parser.error("--inputs is required for a benchmark")
    if not args.worker.is_file() or not os.access(args.worker, os.X_OK) or not args.hip.is_dir():
        parser.error("Provide an executable worker and a HIP directory")
    cases = list(bench.prompts(args.inputs).items()) if args.inputs else []
    if args.reverse:
        cases.reverse()
    if args.mode == "fast" and not args.stdio:
        check_fast_worker(args.worker)
    paths = files(args.model, args.mode, args.projection, args.hash_all)
    digest = sha(args.worker)
    print("Worker SHA-256", digest, file=sys.stderr if args.stdio else sys.stdout, flush=True)
    if args.check:
        return
    run = (args.stdio or args.output).resolve()
    argv, env = launch(args.mode, paths, args.hip.resolve(), run, args.mmap_only, args.all_experts)
    if args.stdio:
        stdio(args.worker.resolve(), run, argv, env)
        return
    run.mkdir(mode=0o700)
    meta = dict(worker=digest, mode=args.mode, reverse=args.reverse, mmap_only=args.mmap_only,
                all_experts=args.all_experts, hash_all=args.hash_all)
    (run / "plan.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    measure([str(args.worker.resolve()), *argv], env, run, args.mode, cases, args.all_experts)


if __name__ == "__main__":
    main()
