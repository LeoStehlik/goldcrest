#!/usr/bin/env python3
"""Check the RC.2 measurements against both the RC.1 capture and the worker pins."""

import itertools
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
sys.path.insert(0, str(HERE.parents[2] / "tools/tiercel"))
import glimmer_loop_check as package

require = package.require


def read(stem):
    return json.loads((RECORDS / (stem + ".json")).read_text())


def equal_fields(left, right, fields):
    return all(left[k] == right[k] for k in fields)


def check_sweep(capture):
    print(f"Capture {capture}")
    widths = (1, 8, 16, 17, 18, 20, 24, 25, 31, 32, 33, 40, 48, 56, 64)
    positions = (128, 768, 2048, 8192, 32768, 100088, 100858)
    expected = itertools.product(widths, positions, (0, 2048), range(12), range(2))
    rows = (RECORDS / capture).read_text().splitlines()
    measured = {}
    for pair, row in zip(expected, rows, strict=True):
        width, first, window, repetition, slot = pair
        mode, position, size, queries, packed, n, ms = row.split()
        require(
            (int(queries), int(position), int(size), int(packed), int(n))
            == (width, first, window, int(window == 0), repetition)
            and mode == ("whole" if (repetition + slot) % 2 else "auto")
            and 0 < float(ms) < math.inf,
            "sweep identity, order or duration",
        )
        if repetition >= 4:
            measured.setdefault((width, first, window, mode), []).append(float(ms))
    require(len(measured) == 420 and all(len(v) == 8 for v in measured.values()), "sweep missing")
    for window in (0, 2048):
        for width in (1, 16, 17, 24, 25):
            auto, whole = (
                median(measured[width, 100858, window, order]) for order in ("auto", "whole")
            )
            print(
                f"One layer at 100,858, window {window}, {width} rows. Auto {auto:.3f} ms, whole {whole:.3f} ms."
            )


def check_workers():
    builds = read("medium-build")
    expected = read("build")
    require(set(builds) == {"stock", "t2"}, "which workers")
    for key, worker in (("stock", package.STOCK), ("t2", package.LOOP)):
        b = builds[key]
        tests = b["ctest_passed_seconds"]
        require(
            b["checked_out"] == package.ORDER_SOURCE
            and b["clean_worker"] == b["tested_worker"] == package.ORDER_DIGESTS[worker]
            and b["exact_comparisons"] == 609
            and b["exact_values"] == 86630400
            and tests.keys() == expected[key]["ctest_passed_seconds"].keys()
            and len(tests) == 14
            and all(0 <= value < math.inf for value in tests.values()),
            "medium build identity or coverage",
        )
        earlier = read("int-" + key + "-quick")
        latest = read("medium-" + key + "-quick")
        require(
            latest["binary_sha256"] == package.ORDER_DIGESTS[worker]
            and earlier["binary_sha256"] == package.FIRST_ORDER_DIGESTS[worker]
            and earlier["passed"] is latest["passed"] is True
            and latest["fixture_sha256"]
            == earlier["fixture_sha256"]
            == package.sha(HERE / "fixtures.json")
            and latest["pairs"] == earlier["pairs"]
            and len(latest["pairs"]) == 17
            and len(latest["runs"]) == 34
            and latest["info"] == earlier["info"]
            and "attention_order=whole" in latest["info"].split(),
            "worker settings or fixture",
        )
        by_name = {}
        for old, new in zip(earlier["runs"], latest["runs"], strict=True):
            require(
                equal_fields(
                    old,
                    new,
                    (
                        "label",
                        "prompt",
                        "prompt_sha256",
                        "tokens",
                        "sha256",
                        "finish",
                        "reused",
                        "fresh",
                    ),
                )
                and equal_fields(old, new, ("termination", "accepted", "offered"))
                and new["label"] not in by_name,
                "quick test diverged",
            )
            by_name[new["label"]] = new
        for cold, warm in latest["pairs"]:
            a, b = by_name[cold], by_name[warm]
            require(
                a["fresh"] == a["prompt"]
                and a["reused"] == 0
                and b["fresh"] + b["reused"] == b["prompt"]
                and equal_fields(a, b, ("prompt", "prompt_sha256", "tokens", "sha256", "finish")),
                "warm/cold pair",
            )
        print(
            f"{key} passed 14 GPU checks, 609 split comparisons, 17 request pairs and 34 comparisons against RC.1."
        )


def check_long():
    earlier = read("long-workload")["whole"]
    newer = read("medium-long")
    require(
        newer["binary"] == package.ORDER_DIGESTS[package.LOOP]
        and earlier["binary"] == package.FIRST_ORDER_DIGESTS[package.LOOP]
        and equal_fields(earlier, newer, ("mode", "info", "clean"))
        and newer["clean"] is True
        and [t["drafted"] for t in newer["pairs"]] == [True, True, True, False],
        "long run identity",
    )
    for before, after in zip(earlier["pairs"], newer["pairs"], strict=True):
        require(after["return_equal"] is True and after["id_matches"] == [True] * 8, "answer match")
        for stage in ("generation", "live", "rebuild"):
            a, b = before[stage], after[stage]
            require(
                equal_fields(
                    a,
                    b,
                    (
                        "inputs",
                        "prompt_sha256",
                        "tokens",
                        "sha256",
                        "finish",
                        "fresh",
                        "reused",
                        "offered",
                        "accepted",
                    ),
                )
                and b["inputs"] == b["reused"] + b["fresh"]
                and b["tokens"] == (513 if stage == "generation" else 8)
                and (b["offered"] > 0) == after["drafted"]
                and 0 < b["wall_ms"] < math.inf
                and 0 <= b["prefill_ms"] < math.inf
                and 0 < b["decode_ms"] < math.inf
                and b["vitals"]["MemAvailable"] >= 24576,
                "100K task mismatch",
            )
        require(
            after["live"]["fresh"] == 17
            and after["rebuild"]["fresh"] == 529
            and after["live"]["inputs"] == 100875
            and equal_fields(
                after["live"],
                after["rebuild"],
                ("inputs", "prompt_sha256", "tokens", "sha256", "finish"),
            ),
            "100K cache setup",
        )
    for version, data in (("RC.1", earlier), ("RC.2", newer)):
        jobs = data["pairs"][:3]

        def ms(stage, field, jobs=jobs):
            return median(row[stage][field + "_ms"] for row in jobs)

        print(
            f"{version} at 100,858. Median 17-row read {ms('live', 'prefill'):.3f} ms, "
            f"complete turn {ms('live', 'wall'):.3f} ms, "
            f"rebuild {ms('rebuild', 'prefill'):.3f} ms, "
            f"complete rebuilt turn {ms('rebuild', 'wall'):.3f} ms. "
            f"513-ID generation {ms('generation', 'decode'):.3f} ms."
        )


def check_medium():
    check_workers()
    check_long()
    check_sweep("medium-sweep.tsv")
    check_sweep("medium-repeat.tsv")


if __name__ == "__main__":
    check_medium()
