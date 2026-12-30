"""Recompute the 2026.12.5 tables from the public records. No GPU or weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs/bench-results/2026-12-30-goldcrest-qwen4"
OLD, NEW, GUFO = "2026.12.4", "2026.12.5", "Gufo 0.45.0"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def load(name):
    with (DATA / (name + ".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(row) for row in f]


def equal(a, b, keys):
    for key in keys:
        check(a[key] == b[key], f"{a['name']}: {key} mismatch")


def sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def throughput(records):
    """Report total tokens / total measured prefill seconds. Include the first read."""
    order = [NEW, GUFO, GUFO, NEW, OLD, OLD]
    check(len(records) == 36, "expected six runs of six prompts")
    timings = {name: [] for name in (OLD, NEW, GUFO)}
    for seq, engine in enumerate(order):
        group = records[seq * 6:seq * 6 + 6]
        check([r["n"] for r in group] == [1031, 4096, 8192] + [32768] * 3, "prompt lengths")
        for r, ref in zip(group, records[:6]):
            equal(r, ref, ("name", "n", "prompt", "answer"))
            check(r["run"] == seq + 1 and r["worker"] == engine, "run order")
            check(r["reuse"] == 0 and sha(r["prompt"]) and 0 < r["ms"] < math.inf, "bad timing or cache hit")
            if engine != GUFO:
                equal(r, ref, ("ids",))
                check(sha(r["scores"]), "missing score digest")
        check(len({r["prompt"] for r in group[-3:]}) == 1, "32K prompt changed")
        if engine != GUFO:
            check(len({r["scores"] for r in group[-3:]}) == 1, "32K scores changed within run")
        timings[engine].extend(r["ms"] for r in group[-3:])
    for name, times in timings.items():
        avg = statistics.mean(times)
        print(f"{name:12s}  {len(times)} reads  {avg/1000:.4f} s  {32_768_000/avg:.2f} tok/s")
    now = statistics.mean(timings[NEW])
    for name in (OLD, GUFO):
        then = statistics.mean(timings[name])
        print(f"vs {name}: {(then-now)/1000:.4f} s saved, rate {then/now-1:+.2%}, time {now/then-1:+.2%}")


def pairs(rows, count, reused):
    # Different boundary passes can repeat a case name. Consume each cold
    # record exactly once instead of looking up the last occurrence in the file.
    pending = {}
    visits = []
    for r in rows:
        name = r["name"]
        if name.endswith("-cold"):
            key = name[:-5]
            check(key not in pending, f"{key}: duplicate cold request before return")
            pending[key] = r
        elif name.endswith("-warm"):
            key = name[:-5]
            check(key in pending, f"{key}: missing preceding cold request")
            cold = pending.pop(key)
            check(cold["reuse"] == 0 and 0 <= r["reuse"] < r["n"], "bad replay lengths")
            equal(r, cold, ("n", "prompt", "ids", "scores", "lp"))
            check(sha(r["scores"]) and sha(r["lp"]), "missing replay output")
            visits.append(r)
    check(not pending, "unpaired cold request")
    check(len(visits) == count and sum(r["reuse"] > 0 for r in visits) == reused, "replay count")
    print(f"{count} cold/replay pairs matched, {reused} with actual reuse, {sum(r['reuse'] for r in visits)} tokens reused")


def compare(rows):
    a, b = rows[:121], rows[121:]
    check(len(a) == len(b) == 121, "paired records")
    for seq, (x, y) in enumerate(zip(a, b)):
        check(x["seq"] == y["seq"] == seq and x["worker"] == OLD and y["worker"] == NEW, "comparison order")
        equal(x, y, ("name", "n", "prompt", "ids", "reuse"))
        check(sha(x["scores"]) and sha(y["scores"]) and sha(x["prompt"]), "missing digest")
        if x["n"] == 131072:
            print(f"131072 tokens, 1 pair: {x['ms']/1000:.4f} -> {y['ms']/1000:.4f} s")
    n = sum(len(r["ids"]) for r in b)
    content = [r for r in b if r["name"] != "spacer"]
    drift = sum(x["scores"] != y["scores"] for x, y in zip(a, b))
    check((n, drift) == (417, 17), "recorded outputs changed")
    print(f"{n} generated IDs matched across {len(b)} requests, {drift} first score vectors differed")
    print(f"Excluding spacers: {len(content)} requests, {sum(len(r['ids']) for r in content)} IDs")
    pairs(b, 21, 17)


def reference(rows):
    check(len(rows) == 2812 and len({r["layer"] for r in rows}) == 40, "expert sample")
    scale = math.fsum(r["ref_sq"] for r in rows)
    for k in ("a", "b"):
        rms = math.sqrt(math.fsum(r[k + "_err_sq"] for r in rows) / scale)
        print(f"Expert probe {k}: relative RMS {rms:.5%}, max {max(r[k + '_max'] for r in rows):.6g}")
    print("Rows with lower squared error:", sum(r["b_err_sq"] < r["a_err_sq"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="also check an unpacked release")
    opt = parser.parse_args()
    meta = json.loads((DATA / "runs.json").read_text())
    sys.path.insert(0, str(HERE))
    from maintenance_check import FAST_BINARY, WIDE_BINARY, WIDE_SOURCE, package
    check(meta["sha256"][OLD] == FAST_BINARY and meta["sha256"][NEW] == WIDE_BINARY, "workers")
    check(meta["engine"] == WIDE_SOURCE and len(meta["ctest"]) == 10, "build or HIP test count")
    throughput(load("reads"))
    compare(load("replay"))
    print("Additional boundary checks on the earlier development binary")
    pairs(load("boundaries"), 33, 25)
    reference(load("expert-error"))
    if opt.package:
        root = opt.package.resolve()
        package(root)
        check(hashlib.sha256((root / "bin/strata").read_bytes()).hexdigest() == WIDE_BINARY, "packaged worker")
        check(json.loads((root / "BUILD.json").read_text())["engine_source"] == WIDE_SOURCE, "packaged source")
        print("Packaged worker matches.")


if __name__ == "__main__":
    main()
