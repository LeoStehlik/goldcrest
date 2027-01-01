#!/usr/bin/env python3
"""Check all release measurements and the optional Goldcrest 2027.1.1 Qwen4 package."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "docs/bench-results/2027-01-01-goldcrest-sustain"
sys.path.insert(0, str(HERE))
from bench_decode import INPUTS
from maintenance_check import SUSTAIN_SOURCE, SUSTAIN_BINARY, package, sustain_manifest
from qwen4_decode import check, compare, digest, load as reference, scores, tps

RUNS = ("forward-1", "reverse-1", "reverse-2", "forward-2")
FILES = ("timing", "rounds", "quality", "scores", "sessions", "other")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load(name):
    return read(DATA / (name + ".jsonl"))


def audit_timing(rows, rounds):
    """Match the observed groups against the separately replayed tree schedule."""
    sizes = defaultdict(list)
    widths = Counter()
    offsets = Counter()
    for r in rounds:
        k, n, w = r["case"], r["tokens"], r["width"]
        check(k in INPUTS and r["offset"] == offsets[k] and 1 <= n <= w <= 8, "verification step")
        sizes[k].append(n)
        widths[k] += w
        offsets[k] += n
    check(offsets == {k: 511 for k in INPUTS} and len(rounds) == 1173 and sum(widths.values()) == 4248,
          "incomplete schedule")
    series = defaultdict(list)
    for r in rows:
        series[r["run"]].append(r)
    check(list(series) == list(RUNS) + ["mtp"], "run order")
    recorded = reference("timing")
    pooled = []
    for name in (*RUNS, "mtp"):
        data = series[name]
        order = list(reversed(INPUTS)) if name.startswith("reverse") else list(INPUTS)
        check([r["case"] for r in data] == order, "prompt order")
        compare(data, recorded, mtp=name == "mtp")
        for r in data:
            k = r["case"]
            check(0 <= r["accepted"] <= r["proposed"], "proposal counts")
            if name == "mtp":
                continue
            # This separation is a property of the captures, never a filter on decode time.
            gaps = r["gaps_ns"]
            starts = [i for i, dt in enumerate(gaps) if dt > 5_000_000]
            check(starts and starts[0] == 0, "missing first group")
            observed = [b - a for a, b in zip(starts, starts[1:] + [len(gaps)])]
            check(observed == sizes[k] and len(starts) == r["steps"] and r["rows"] == widths[k],
                  "verification group sizes")
            check(r["accepted"] == 511 - len(starts), "accepted tokens")
            pooled.append(r)
        print(f"{name} {tps(data):.3f} tok/s")
    check(sum(len(r["gaps_ns"]) for r in pooled) == 12264, "decode denominator")
    print(f"Four DFlash2 passes, 12,264 intervals, {tps(pooled):.3f} tok/s including all pauses")
    return pooled


def audit_answers(answers, vectors):
    ref = [r for r in reference("quality") if r["run"] == "ordinary"]
    check(len(answers) == len(ref) == 112, "quality count")
    for a, b in zip(answers, ref):
        check(all(a[k] == b[k] for k in ("case", "group", "prompt_hash", "output_hash", "inputs",
                                        "output_tokens", "finish", "cached", "grade")), "quality comparison")
        check(a["cached"] == 0 and a["cap"] == (4096 if a["group"].endswith("-high") else 512),
              "quality conditions")
    check(sum(r["output_tokens"] for r in answers) == 4491, "quality budget")
    print("All 112 replies matched ordinary 2026.12.5, including its errors (4,491 tokens).")
    scores(vectors)
    previous = {(r["case"], r["offset"]): r["ordinary"] for r in reference("scores")}
    check(all(r["candidate"] == previous[r["case"], r["offset"]] for r in vectors),
          "changed score reference")


def audit_sessions(rows, other):
    check(len(rows) == len({r["case"] for r in rows}) == 30, "session calls")
    stopped = completed = replayed = changed = 0
    for r in rows:
        k = r["case"]
        check(digest(r["prompt_hash"]) and digest(r["output_hash"]) and r["output_tokens"] > 0,
              "session record")
        check(digest(r["prefix"]) and r["prefix"] == r["previous_prefix"], "session prefix")
        check(r["cached"] == r["previous_cached"], "different cache reuse")
        if r["stop"]:
            check(k.endswith("-cancel") and r["finish"] == "cancel" and
                  r["stop"] <= min(r["output_tokens"], r["previous_tokens"]) < 160, "cancellation")
            stopped += 1
        else:
            check(r["finish"] == "length" and r["output_hash"] == r["previous_output"] and
                  r["output_tokens"] == r["previous_tokens"], "session answer")
            completed += r["output_tokens"]
        if k.endswith(("-extend", "-continue", "-after-restore")):
            cold = r["replay"]
            check(cold["cached"] == 0 and r["cached"] > 0, "missing reuse or cold replay")
            check(all(r[f] == cold[f] for f in ("case", "inputs", "prompt_hash", "output_tokens",
                                                 "output_hash", "finish")), "replay answer")
            replayed += cold["output_tokens"]
            changed += int(r["contiguous"] is False)
    check((stopped, completed, replayed, changed) == (4, 1629, 563, 6), "session coverage")
    print("26 completed calls and four stops matched 2026.12.6. Ten cold replays matched the cached requests.")
    check([r["case"] for r in other] == ["chat", "reason", "code", "tools"], "additional cases")
    for r in other:
        check(r["output_tokens"] == r["cap"] == 513 and r["finish"] == "length" and
              len(r["gaps_ns"]) == 512 and r["cached"] == 0 and r["output_hash"] == r["lab_output"]
              and digest(r["output_hash"]), "additional output")
    print("Four separate comparisons matched the lab worker (2,052 tokens).")


def verify(root=None):
    info = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    cfg = sustain_manifest(ROOT, "0" * 40)
    check((info["version"], info["engine"], info["binary"], info["target"], info["model"]) ==
          ("2027.1.1", SUSTAIN_SOURCE, SUSTAIN_BINARY, "gfx1151", "Qwen4-35B-A3B"), "worker identity")
    check(info["drafter"] == cfg["dflash2"], "drafter identity")
    check(len(set(info["ctest"])) == 10 and info["selftests"] ==
          ["gdn_parity --selftest", "gr_parity --selftest"], "HIP checks")
    check(info["helper"] == sha(HERE / "bench_decode.py"), "benchmark client")
    launcher = ROOT / "start.py" if (ROOT / "BUILD.json").is_file() else HERE / "release/start.py"
    check(info["launcher"] == sha(launcher), "launcher identity")
    check(set(info["sha256"]) == set(FILES), "incomplete manifest")
    for key in FILES:
        check(sha(DATA / (key + ".jsonl")) == info["sha256"][key], key + " checksum")
    audit_timing(load("timing"), load("rounds"))
    audit_answers(load("quality"), load("scores"))
    audit_sessions(load("sessions"), load("other"))
    if root is not None:
        root = root.resolve()
        identity = package(root)
        check(identity["revision"] == "2027.1.1", "wrong packaged revision")
        check(sha(root / "start.py") == info["launcher"] and
              sha(root / "tools/tiercel/bench_decode.py") == info["helper"], "packaged tools")
        print("Verified Goldcrest 2027.1.1, the draft projection and both launch profiles.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--package", type=Path, help="directory with the extracted release")
    parser.add_argument("--compare", type=Path, help="new bench_decode.py run at 512 tokens")
    parser.add_argument("--mtp", action="store_true", help="compare this new run to MTP")
    args = parser.parse_args()
    if args.mtp and not args.compare:
        parser.error("--mtp requires --compare")
    verify(args.package)
    if args.compare:
        compare(read(args.compare), reference("timing"), args.mtp)
