#!/usr/bin/env python3
"""Check and pool the five cold runs for Goldcrest v2027.1.2. Requires only Python."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs/bench-results/2027-01-02-goldcrest-flash-next"
sys.path.insert(0, str(HERE))
from bench_decode import INPUTS
from maintenance_check import FLASH, FLASH_DECODE_BINARY, FLASH_DECODE_MODEL, FLASH_DECODE_REVISION

BASELINE = "ff9e45ca53e6bb7d3b98fc91e5fe17c42c50d292df3c5aa5dbbe8dce428e1220"
RUNS = {
    "ordinary": ("ordinary", BASELINE, False, False),
    "published-forward": ("stock", FLASH, False, False),
    "fast-reverse": ("fast", FLASH_DECODE_BINARY, True, False),
    "fast-forward": ("fast", FLASH_DECODE_BINARY, False, False),
    "published-reverse": ("stock", FLASH, True, False),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read_run(folder, name):
    mode, worker, reverse, all_experts = RUNS[name]
    plan = json.loads((folder / "plan.json").read_bytes())
    require(plan == dict(mode=mode, worker=worker, reverse=reverse, all_experts=all_experts,
                         mmap_only=False, hash_all=False), name + " profile")
    rows = [json.loads(row) for row in (folder / "timing.jsonl").read_bytes().splitlines()]
    names = list(reversed(INPUTS)) if reverse else list(INPUTS)
    require([r["case"] for r in rows] == names, name + " prompt order")
    for row in rows:
        key = row["case"]
        prefix = name + "/" + key
        require((row["inputs"], row["prompt_hash"]) == INPUTS[key], prefix + " prompt")
        require(row["cached"] == 0 and row["finish"] == "length" and
                row["cap"] == row["output_tokens"] == 512, prefix + " cold length")
        require(re.fullmatch(r"[a-f0-9]{64}", row["output_hash"]), prefix + " digest")
        gaps = row["gaps_ns"]
        require(len(gaps) == 511 and all(type(g) is int and g >= 0 for g in gaps) and sum(gaps) > 0,
                prefix + " gaps")
        require(0 < row["first_ns"] <= row["wall_ns"] - sum(gaps) and
                math.isfinite(row["prefill_ms"]) and row["prefill_ms"] > 0, prefix + " timing")
    return rows


def summary(rows, answers):
    gaps = [n for row in rows for n in row["gaps_ns"]]
    return {
        "requests": len(rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "equal_replies": sum(row["output_hash"] == answers[row["case"]] for row in rows),
        "gaps": len(gaps),
        "time_ns": sum(gaps),
        "decode_tps": len(gaps) * 1e9 / sum(gaps),
        "prefill_tps": 1000 * sum(r["inputs"] for r in rows) / sum(r["prefill_ms"] for r in rows),
        "max_gap_ms": max(gaps) / 1e6,
    }


def results(folder=DATA):
    files = {f"{run}/{file}" for run in RUNS for file in ("plan.json", "timing.jsonl")}
    pending = set(files)
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, rel = line.split("  ", 1)
        require(rel in pending, "unexpected file " + rel)
        require(hashlib.sha256((folder / rel).read_bytes()).hexdigest() == digest, rel + " checksum")
        pending.remove(rel)
    require(not pending, "incomplete checksum list")
    data = {n: read_run(folder / n, n) for n in RUNS}
    ref = {r["case"]: r["output_hash"] for r in data["ordinary"]}
    conditions = {"all": lambda n: True, "prose": lambda n: n.startswith("prose_"),
                  "code": lambda n: n.startswith("code_"), "4k": lambda n: n.endswith("_4k"),
                  "32k": lambda n: n.endswith("_32k"), "128k": lambda n: n.endswith("_128k")}
    conditions.update({k: (lambda n, key=k: n == key) for k in INPUTS})
    out = {}
    for case, include in conditions.items():
        def pool(label):
            rows = [r for order in ("forward", "reverse") for r in data[label + "-" + order] if include(r["case"])]
            return summary(rows, ref)
        stock, fast = pool("published"), pool("fast")
        require(fast["requests"] == fast["equal_replies"], "output changed for " + case)
        gain = 100 * (fast["decode_tps"] / stock["decode_tps"] - 1)
        out[case] = dict(published=stock, fast=fast, gain_percent=gain)
    return dict(model=FLASH_DECODE_MODEL, revision=FLASH_DECODE_REVISION, groups=out,
                runs={k: summary(v, ref) for k, v in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = results()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(f"Goldcrest v{report['revision']} · {report['model']}")
    print("sample         R2.2 tok/s   fast tok/s       gain   fast replies matching ordinary")
    for case, rec in report["groups"].items():
        old, fast = rec["published"], rec["fast"]
        print(f"{case:12s} {old['decode_tps']:12.3f} {fast['decode_tps']:12.3f} "
              f"{rec['gain_percent']:+9.3f}%   {fast['equal_replies']}/{fast['requests']}")
    r = report["groups"]["all"]["fast"]
    print(f"Verified {r['gaps']:,} intervals and all {r['output_tokens']:,} fast output tokens against ordinary T2.")


if __name__ == "__main__":
    main()
