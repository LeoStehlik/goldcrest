#!/usr/bin/env python3
"""Check published Glimmer v2026.12.2 measurements against an unpacked runtime."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/tiercel"))
import glimmer_loop_check as package

require = package.require
COMPARE = ("label", "prompt", "prompt_sha256", "tokens", "sha256", "finish", "fresh", "reused")


def read(name):
    return json.loads((HERE / "records" / f"{name}.json").read_bytes())


def check_runs(family, digest, case, data):
    default = case == "default"
    order = "whole" if default else "auto"
    expected = read(f"{'medium' if default else 'default'}-{family}-quick")
    require(data["binary_sha256"] == digest, "wrong executable")
    require(
        data["fixture_sha256"] == expected["fixture_sha256"] == package.sha(HERE / "fixtures.json"),
        "fixture mismatch",
    )
    info = data["info"].split()
    require(data["requested_order"] == (None if default else "auto"), "unexpected override")
    require(
        [v for v in info if v.startswith("attention_order=")] == [f"attention_order={order}"],
        "wrong order",
    )
    require("drafter=dflash2" in info and "backend=hip" in info, "wrong configuration")
    if family == "t2":
        require("passes=2" in info and f"loop_sha256={package.ADAPTER}" in info, "wrong adapter")
    else:
        require(not any(v.startswith(("passes=", "loop_sha256=")) for v in info), "unexpected loop")
    rows = {r["label"]: r for r in data["runs"]}
    require(len(rows) == len(data["runs"]) == len(expected["runs"]) == 34, "incomplete run")
    for row, control in zip(data["runs"], expected["runs"], strict=True):
        require(
            all(row[k] == control[k] for k in COMPARE), f"{control['label']} departs from reference"
        )
    require(data["pairs"] == expected["pairs"] and len(data["pairs"]) == 17, "wrong comparison set")
    mismatches = []
    for cold, other in data["pairs"]:
        a, b = rows[cold], rows[other]
        require(a["prompt_sha256"] == b["prompt_sha256"] and a["reused"] == 0, "unequal inputs")
        if any(a[k] != b[k] for k in ("sha256", "tokens", "finish")):
            mismatches.append(other)
    count = 0 if default else {"stock": 4, "t2": 1}[family]
    require(len(mismatches) == count and data["passed"] is default, "unexpected mismatch count")
    require(data.get("failures", []) == expected.get("failures", []), "wrong discrepancies")
    print(
        f"{family:5} {case:7} {17 - count}/17 pairs match"
        + (f"  {', '.join(mismatches)}" if count else "")
    )


def check_http(family, digest, data):
    expected = read("tool-result")[family]
    require(data["worker"] == digest and data["model"] == expected["model"], "wrong server worker")
    require(data["worker_default"] is True and data["order"] == "whole", "unexpected HTTP override")
    require(
        data["effort"] == "xhigh" and data["exact_visible_answers"] is True, "tool trace changed"
    )
    require(len(data["calls"]) == len(expected["calls"]) == 7, "incomplete HTTP trace")
    for row, control in zip(data["calls"], expected["calls"], strict=True):
        # Wall time and time to first visible content vary between replays.
        for key in control.keys() - {"wall_s", "first_content_s"}:
            require(row[key] == control[key], f"{control['label']} changed {key}")
    print(f"{family:5} HTTP    7/7 steps agree with the tool replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path, help="glimmer-order-checks.json release asset")
    args = parser.parse_args()
    revision = package.check_workers(ROOT, ordered=True)
    data = json.loads(args.checks.read_bytes())
    require(
        data["tag"] == "v" + package.TEXT_VERSION and data["source"] == revision, "wrong release"
    )
    require(data["build_sha256"] == package.sha(ROOT / "BUILD.json"), "different build record")
    for family, exe in (("stock", package.STOCK), ("t2", package.LOOP)):
        digest = package.TEXT_DIGESTS[exe]
        worker = data["workers"][family]
        for case in ("default", "auto"):
            check_runs(family, digest, case, worker[case])
        check_http(family, digest, worker["http"])


if __name__ == "__main__":
    main()
