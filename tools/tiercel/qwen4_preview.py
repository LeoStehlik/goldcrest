"""Verify the synthetic 2026.12.3 records offline, including interleaved RAM restores."""
import json
from statistics import median
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_latency import DATA, compare, require
from maintenance_check import ORDER_BINARY, QWEN


def load(name):
    return json.loads((DATA / name).read_text())


def main():
    pairs = [json.loads(line) for line in (DATA / "pairs.jsonl").read_text().splitlines()]
    for filename, inputs, arms in (
        ("release.json", pairs, ("released", "preview", "timing")),
        ("release-variation.json", load("variation-inputs.json"), ("released", "preview")),
    ):
        for arm, results in load(filename).items():
            require(results["sha256"] == (QWEN if arm == "released" else ORDER_BINARY), arm)
            require(all(set(row) == {"cold", "prime", "repeat"} for row in results["rows"]), filename)
        compare(filename, inputs, arms)
    ref = load("release.json")["released"]["rows"]
    parked = load("parked.json")
    require(parked["sha256"] == ORDER_BINARY and len(parked["rows"]) == 12, "parking run")
    hits = []
    for group, pair in enumerate(((0, 3), (8, 12), (7, 10))):
        for j, index in enumerate(pair + pair):
            request = parked["rows"][4 * group + j]
            target = ref[index]["prime" if j < 2 else "cold"]
            for field in ("prompt", "n", "cap", "ans", "lp", "fp32_sha256"):
                require(request[field] == target[field], (group, j, field))
            require(0 <= request["reuse"] < request["n"] and request["ms"] > 0, (group, j))
            require(bool(request["reuse"]) == (j >= 2 and index != 7), (group, j, "reuse"))
            if request["reuse"]:
                hits.append(request["ms"])
    print("Parked returns matched 6/6, hits", len(hits), "hit median ms", median(hits))


if __name__ == "__main__":
    main()
