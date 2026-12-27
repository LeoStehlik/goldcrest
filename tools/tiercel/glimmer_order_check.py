#!/usr/bin/env python3
"""Exercise text inference with fresh, cached, drafted and generated prefixes.

Run once per binary. Compares every emitted token ID and termination reason.
The separate diagnostic worker checks hidden state and deliberate draft rejection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from glimmer_check import ROOT, Worker, check, digest
from glimmer_loop_check import ADAPTER, sha

FIXTURE = ROOT / "docs/bench-results/2026-12-27-glimmer-ordered-attention/fixtures.json"
SOURCE = "2c3e76dba61d27bd477acc9b5ef7195ff1dbdf25eb3976c0f4cb9337d7ccf02a"


def fixtures():
    raw = FIXTURE.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == SOURCE, "unexpected test inputs")
    return json.loads(raw)


def check_ledger(entry):
    # v2026.12.1, changes-04, fresh stock and T2 both return 86 and EOS.
    check(
        entry["finish"] == "eos"
        and entry["tokens"] == 2
        and entry["sha256"] == "0a7ae0e7673f086e0674b8af5378e3ca06efb4a7e0a430939db1d3fe1efc7872",
        "the original RIDGE ledger answer changed",
    )


def compare(control, candidate, reuse):
    """Refuse a false pass through silent full replay, truncation or changed IDs."""
    name = candidate["label"]
    check(control["reused"] == 0 and control["fresh"] == control["prompt"], "control was warm")
    check(
        candidate["reused"] == reuse and candidate["fresh"] == control["prompt"] - reuse,
        f"{name} did not run at the requested split",
    )
    for key in ("prompt", "prompt_sha256", "tokens", "sha256", "finish"):
        check(control[key] == candidate[key], f"{name} changed {key} versus {control['label']}")


def record_pair(report, control, candidate, reuse):
    """Continue through visible output differences, but never hide a broken run."""
    try:
        compare(control, candidate, reuse)
    except RuntimeError as err:
        report.setdefault("failures", []).append(str(err))
    report.setdefault("pairs", []).append([control["label"], candidate["label"]])


def exercise(worker, report):
    data = fixtures()
    ledger, review = data["ledger"], data["review"]

    def clear():
        worker.send("CLEAR")
        check(worker.line() == "CLEARED", "could not clear the prefix cache")

    def read(label, ids, count, *, draft=False, cache=False, save=False):
        opts = f"temperature=0 cache_prompt={int(cache)} ckpt={int(save)} dflash2={int(draft)}"
        out, _ = worker.run(label, ids, count, opts)
        entry = report["runs"][-1]
        check(entry["finish"] in ("eos", "length"), f"{label} stopped unexpectedly")
        check(
            entry["prompt_sha256"] == digest(ids) and entry["sha256"] == digest(out),
            "wrong token stream",
        )
        if not draft:
            check(entry["offered"] == 0, "target-only control used a draft")
        return out, entry

    def paired(control, trial, reuse):
        record_pair(report, control, trial, reuse)

    # The ledger is an unmodified v2026.12.1 immediate-answer prompt.
    # Longer inputs are numerical controls with extra filler before the last 64 IDs.
    for size, tails in [
        (1617, (1, 16, 17)),
        (2047, (16,)),
        (2048, (17,)),
        (2049, (1, 16)),
        (4097, (1, 16, 17)),
    ]:
        pad = (ledger[64:1024] * 3)[: size - len(ledger)]
        ids = ledger[:-64] + pad + ledger[-64:]
        check(len(ids) == size, "bad fixture size")
        clear()
        _, cold = read(f"{size}-target", ids, 12)
        if size == len(ledger):
            check_ledger(cold)
        _, drafted = read(f"{size}-draft", ids, 12, draft=True)
        paired(cold, drafted, 0)
        for tail in tails:
            clear()
            head = ids[:-tail]
            _, entry = read(f"{size}-{tail}-head", head, 1, cache=True, save=True)
            check(entry["reused"] == 0, "setup read reused a previous prompt")
            _, warm = read(f"{size}-{tail}-warm", ids, 12, draft=True, cache=True)
            paired(cold, warm, len(head))

    # Uninterrupted generation includes a partial DFlash proposal. The last
    # prediction has not been committed, so the follow-up must read 17 tokens.
    clear()
    prior, generation = read("generate", review, 513, draft=True, cache=True, save=True)
    check(generation["reused"] == 0 and len(prior) == 513, "history length changed")
    check(generation["offered"] > generation["accepted"] > 0, "no partial draft coverage")
    prompt = review + prior + data["suffix"]
    _, warm = read("continuation", prompt, 8, draft=True, cache=True)
    clear()
    _, cold = read("continuation-target", prompt, 8)
    paired(cold, warm, len(prompt) - 17)
    clear()
    _, reference = read("generate-target", review, 513)
    paired(reference, generation, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument(
        "--weights", required=True, type=Path, help="directory with INT4 and INT4-assistant"
    )
    parser.add_argument(
        "--loop-adapter", type=Path, help="v2026.12.1 T2 sidecar for the loop binary"
    )
    parser.add_argument(
        "--report", type=Path, required=True, help="new file for content-free evidence"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--default-control", action="store_true",
        help="check the original v2026.12.1 worker with no attention switch",
    )
    group.add_argument(
        "--attention-order", choices=("auto", "whole"),
        help="force a compatible worker to use this order. The default tests the released text policy.",
    )
    args = parser.parse_args()
    command = [
        str(args.exe.resolve()),
        "--serve",
        *(["--attention-order", args.attention_order] if args.attention_order else []),
        "--model",
        str(args.weights / "INT4"),
        "--dflash-model",
        str(args.weights / "INT4-assistant"),
        "--ctx",
        "8192",
        "--chunk",
        "2048",
        "--conversation-cache-mib",
        "2048",
        "--conversation-cache-slots",
        "2",
        "--min-free-mib",
        "16384",
    ]
    if args.loop_adapter:
        check(sha(args.loop_adapter) == ADAPTER, "unexpected loop adapter")
        command += ["--loop-adapter", str(args.loop_adapter)]
    report = {"passed": False, "binary_sha256": sha(args.exe), "fixture_sha256": SOURCE, "runs": []}
    report["requested_order"] = args.attention_order
    with args.report.open("x", encoding="utf-8") as dst:
        try:
            with Worker(command, report) as worker:
                info = report["info"].split()
                order = [v for v in info if v.startswith("attention_order=")]
                expected = "attention_order=" + (args.attention_order or "whole")
                check(
                    (order in ([], ["attention_order=auto"]) if args.default_control else order == [expected])
                    and "drafter=dflash2" in info,
                    "unexpected attention order or missing DFlash-2",
                )
                if args.loop_adapter:
                    check(
                        "loop_sha256=" + ADAPTER in info
                        and "visits=68" in info
                        and "passes=2" in info,
                        "wrong loop configuration",
                    )
                else:
                    check("passes=2" not in info, "unexpected loop adapter")
                exercise(worker, report)
            check(worker.process.returncode == 0, "unclean worker exit")
            check(len(report["runs"]) == 34 and len(report["pairs"]) == 17, "incomplete comparison")
            report["passed"] = not report.get("failures")
        finally:
            json.dump(report, dst, indent=2, allow_nan=False)
            dst.write("\n")
    if not report["passed"]:
        raise SystemExit("\n".join(report["failures"]))
    print(f"{len(report['pairs'])} matching pairs, {len(report['runs'])} requests")


if __name__ == "__main__":
    main()
