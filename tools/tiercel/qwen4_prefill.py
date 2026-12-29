#!/usr/bin/env python3
"""Verify the paired gfx1151 measurements with Python alone, optionally check a release directory."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import maintenance_check as check

REPORT = HERE.parents[1] / "docs" / "bench-results" / "2026-12-29-qwen4-prefill"
LENGTHS = (1031, 4096, 8192, 32768, 131072)
RECORDS = {"A": 10, "B": 121}
ARMS = {"original": check.ORDER_BINARY, "overlap": check.FAST_BINARY}
SWITCHES = {f"STRATA_HALO_Q4_{s}": "1" for s in ("EXPERT_WMMA", "GATES", "SIDE_Z", "SIDE_SHARED")}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    data = defaultdict(list)
    meta = json.loads((REPORT / "runs.json").read_text())
    for line in (REPORT / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        data[row["run"]].append(row)
    require(set(data) == set(meta) == {a + s for a in ARMS for s in RECORDS}, "unexpected runs")
    for s, count in RECORDS.items():
        for arm, digest in ARMS.items():
            label = arm + s
            require(meta[label]["binary"] == digest, f"binary {label}")
            require(len(data[label]) == meta[label]["records"] == count, f"requests {label}")
        baseline = meta["original" + s]["env"]
        require(not SWITCHES.keys() & baseline.keys(), "unexpected baseline switch")
        require(dict(baseline, **SWITCHES) == meta["overlap" + s]["env"], f"settings {s}")
        for i, (left, right) in enumerate(zip(data["original" + s], data["overlap" + s])):
            label = f"{s} {i} {left['name']}"
            for field in ("prompt", "scores", "top5"):
                require(len(bytes.fromhex(left[field])) == 32, f"{label} {field}")
            for field in ("name", "n", "prompt", "opts", "cap", "reuse", "ans", "finish", "scores", "rows", "top5"):
                require(left[field] == right[field], f"{label} mismatch in {field}")
    rows = data["overlapA"] + data["overlapB"]
    warm = [r for r in rows if r["name"].endswith("-warm")]
    counts = (len(rows), sum(r["name"] == "spacer" for r in rows), sum(len(r["ans"]) for r in rows),
              sum(r["rows"] for r in rows), len(warm), sum(r["reuse"] > 0 for r in warm))
    require(counts == (131, 55, 442, 366, 21, 17), f"unexpected totals {counts}")
    print("Matched 131 requests including 55 spacers, 442 token IDs, 366 logprob rows and 131 first-score hashes.")
    print("Cold prompt tokens    v2026.12.3 tok/s    v2026.12.4 tok/s    seconds saved")
    for i, n in enumerate(LENGTHS):
        reads = {arm: [data[arm + s][2 * i] for s in RECORDS] for arm in ARMS}
        for pair in reads.values():
            require(pair[0]["prompt"] == pair[1]["prompt"], f"prompt at {n}")
            for r in pair:
                require(r["n"] == n and r["name"] == f"p{i}-{n}" and r["reuse"] == 0
                        and r["cap"] == 8 and 0 < r["ms"] < float("inf"), f"cold read at {n}")
        before, after = [statistics.mean(r["ms"] for r in pair) / 1000 for pair in reads.values()]
        print(f"{n:>18} {n/before:>19.1f} {n/after:>19.1f} {before-after:>16.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="also check an unpacked Qwen4 2026.12.4 release")
    args = parser.parse_args()
    verify()
    if args.package:
        root = args.package.resolve()
        b = json.loads((root / "BUILD.json").read_text())
        require(b == check.prefill_manifest(HERE.parents[1], b["control_source"]), "package profile")
        require(hashlib.sha256((root / "bin/strata").read_bytes()).hexdigest() == check.FAST_BINARY, "worker")
        check.package(root)
        print("Packaged default profile and measured worker match.")


if __name__ == "__main__":
    main()
