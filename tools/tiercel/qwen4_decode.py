#!/usr/bin/env python3
"""Check the Goldcrest Qwen4 2026.12.6 measurements and, optionally, the extracted package."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs/bench-results/2026-12-31-goldcrest-release"
sys.path.insert(0, str(HERE))
from bench_decode import INPUTS
from maintenance_check import DECODE_BINARY, DECODE_SOURCE, WIDE_BINARY, dflash2_profile, package

RUNS = ("ordinary", "fixed", "measured", "mtp-old", "mtp-new")
FILES = ("timing", "rounds", "reads", "quality", "scores", "cache", "conversations")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def load(key):
    return [json.loads(line) for line in (DATA / (key + ".jsonl")).read_text().splitlines()]


def matches(rows, control):
    return sum((r["output_tokens"], r["output_hash"]) ==
               (control[r["case"]]["output_tokens"], control[r["case"]]["output_hash"]) for r in rows)


def tps(rows):
    gaps = [n for r in rows for n in r["gaps_ns"]]
    return len(gaps) * 1e9 / sum(gaps)


def validate_timing(r, cap):
    key = r["case"]
    check(key in INPUTS and (r["inputs"], r["prompt_hash"]) == INPUTS[key], "unexpected input")
    n = r["output_tokens"]
    check(r["cached"] == 0 and r["cap"] == cap and 1 < n <= cap, "wrong budget or cache hit")
    check(r["finish"] == "stop" or (n == cap and r["finish"] == "length"), "invalid finish")
    check(digest(r["output_hash"]), "missing answer digest")
    gaps = r["gaps_ns"]
    check(len(gaps) == n - 1 and all(type(g) is int and g >= 0 for g in gaps), "intervals")
    check(0 < sum(gaps) <= r["wall_ns"] - r["first_ns"] and r["first_ns"] > 0, "wall time")


def compare(rows, recorded, mtp=False):
    """Check a new bench_decode run against the same six ordinary or MTP replies."""
    order = [r["case"] for r in rows]
    check(order in (list(INPUTS), list(reversed(INPUTS))), "expected the six prompts in forward or reverse order")
    cap = rows[0]["cap"]
    check(cap == 512, "unsupported budget for this reference")
    name = "mtp-old" if mtp else "ordinary"
    ref = {r["case"]: r for r in recorded if r["run"] == name}
    changed = []
    for r in rows:
        validate_timing(r, cap)
        key = r["case"]
        if any(r[k] != ref[key][k] for k in ("output_hash", "output_tokens", "finish")):
            changed.append(key)
    print(f"Local run, {cap} cap, {tps(rows):.2f} tok/s, {6 - len(changed)}/6 match {name}")
    check(not changed, "changed answers on " + ", ".join(changed))


def timings(rows):
    grouped = defaultdict(list)
    for r in rows:
        name = r["run"]
        validate_timing(r, 512)
        grouped[name].append(r)
    check(set(grouped) == set(RUNS), "missing or extra series")
    for name in RUNS:
        check([r["case"] for r in grouped[name]] == list(INPUTS), f"case order in {name}")
    refs = {tag: {r["case"]: r for r in grouped[tag]} for tag in ("ordinary", "mtp-old")}
    for name in RUNS:
        current = grouped[name]
        ref = "mtp-old" if name.startswith("mtp-") else "ordinary"
        matched = matches(current, refs[ref])
        gaps = [g for r in current for g in r["gaps_ns"]]
        prose, code = ([r for r in current if r["case"].startswith(k)] for k in ("prose", "code"))
        print(f"{name:13} {len(gaps):4d} gaps, {sum(gaps)/1e9:7.3f} s, {tps(current):6.2f} tok/s, "
              f"prose {tps(prose):6.2f}, code {tps(code):6.2f}, longest {max(gaps)/1e6:8.2f} ms, "
              f"{matched}/6 match {ref}")
        if name in ("measured", "mtp-new"):
            check(matched == 6, f"recorded answers changed in {name}")
    main = grouped["measured"]
    check(sum(r["output_tokens"] for r in main) == 3072 and round(tps(main), 2) == 90.17, "six-prompt result")
    check(round(tps(main[:2]), 2) == 95.78, "short-pair result")
    print(f"Short pair alone {tps(main[:2]):.2f} tok/s")


def rounds(rows):
    positions = {key: n for key, (n, _) in INPUTS.items()}
    for row in rows:
        key = row["case"]
        check(positions[key] == row["position"], "noncontiguous verification window")
        check(0 <= row["accepted"] < row["width"] <= 8, "window bounds")
        positions[key] += 1 + row["accepted"]
    check(all(positions[k] == INPUTS[k][0] + 511 for k in INPUTS), "missing steps")
    total = sum(r["width"] for r in rows)
    check((len(rows), total) == (1186, 4324), "verification counts")
    print(f"{len(rows)} verification steps, {total} rows after the six first tokens")


def quality(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["case"]
        bucket = groups[r["group"], r["run"]]
        check(key not in bucket and r["output_tokens"] > 0 and r["cached"] == 0, "quality record")
        check(digest(r["prompt_hash"]) and digest(r["output_hash"]), "quality digest")
        bucket[key] = r
    sizes = {"json-direct": 64, "json-high": 8, "math-direct": 20, "math-high": 20}
    check(len(groups) == 10, "quality series count")
    for label, size in sizes.items():
        ref = groups[label, "ordinary"]
        tags = ("ordinary", "candidate", "fixed") if label.startswith("json") else ("ordinary", "candidate")
        for tag in tags:
            data = groups[label, tag]
            check(len(data) == size and data.keys() == ref.keys(), "quality question set")
            for k, r in data.items():
                check((r["prompt_hash"], r["inputs"]) == (ref[k]["prompt_hash"], ref[k]["inputs"]), "quality prompt")
                if tag == "candidate":
                    check(r["grade"] == ref[k]["grade"] and r["finish"] == ref[k]["finish"], "grade mismatch")
            n = matches(data.values(), ref)
            if tag == "candidate":
                check(n == size, "quality answers differ")
            outcomes = Counter(r["grade"] for r in data.values())
            print(f"{label} {tag} {outcomes['pass']}/{size} correct, {n}/{size} match ordinary, "
                  f"{sum(x['output_tokens'] for x in data.values())} tokens, {dict(outcomes)}")


def scores(rows):
    counts = Counter()
    for r in rows:
        check(r["offset"] == counts[r["case"]], "decision order")
        check(0 <= r["depth"] <= r["slot"] < r["width"] <= 8, "decision path")
        check(digest(r["ordinary"]) and r["ordinary"] == r["candidate"], "selected score row")
        counts[r["case"]] += 1
    check(counts == {"prose_4k": 128, "code_4k": 128, "tools": 128, "effort_05": 92}, "score cases")
    print(f"{len(rows)} full FP32 score rows matched ({len(rows) * 248320:,} scores), separate diagnostic")


def reads(rows):
    expected = [(tag, n) for tag in ("mtp-old", "first", "mtp-new", "second") for n in (32768, 131072)]
    check([(r["run"], r["inputs"]) for r in rows] == expected, "prefill sequence")
    for r in rows:
        n = r["inputs"]
        check(not r["cached"] and r["order"] == (n == 131072) and r["first_ns"] > 0, "cold read")
        check(digest(r["prompt_hash"]) and digest(r["output_hash"]), "read hashes")
        check(r["prompt_hash"] == rows[r["order"]]["prompt_hash"], "cold prompt changed")
        check((r["output_tokens"], r["output_hash"]) ==
              (rows[r["order"]]["output_tokens"], rows[r["order"]]["output_hash"]), "cold answer changed")
        check(0 < r["prefill_ms"] and math.isfinite(r["prefill_ms"]), "prefill duration")
        print(f"{r['run']:8} {n:6} prompt tokens in {r['prefill_ms'] / 1000:.4f} s, "
              f"{n * 1000 / r['prefill_ms']:.1f} tok/s")


def replay(pairs, visits):
    cases = (("code_4k", 5079, 5), ("exact32768", 32768, 7), ("prose_32k", 31269, 5))
    check(len(pairs) == 12, "missing cache pairs")
    for j, mode in enumerate(("df", "new")):
        for i, (name, n, fresh) in enumerate(cases):
            offset = 6 * j + 2 * i
            cold, warm = pairs[offset:offset + 2]
            for row, temp, read in ((cold, "cold", n), (warm, "warm", fresh)):
                check((row["case"], row["variant"], row["worker"]) ==
                      (name + "-" + temp, mode, DECODE_BINARY), "cache case or worker")
                check((row["prompt_tokens"], row["fresh"], row["cached"]) == (n, read, n - read), "cache counts")
                check(digest(row["prompt_hash"]) and digest(row["output_hash"]), "cache digest")
                check(row["prompt_hash"] == pairs[i * 2]["prompt_hash"], "cache input")
                ending = (4, "stop") if name == "exact32768" else (96, "length")
                check((row["output_tokens"], row["finish"]) == ending, "cache answer length")
            check(cold["output_hash"] == warm["output_hash"], "cached answer changed")
    print("Default MTP and DFlash2 each matched all three cold replies after prefix reuse.")
    check(len(visits) == 18, "missing HTTP visits")
    for idx, row in enumerate(visits):
        mode, i = ("old", "new", "df")[idx // 6], idx % 6
        ident = ("73481-7825", "52136-1912")[i % 2]
        check((row["spec"], row["variant"]) == (f"{ident}-{i // 2}", mode), "HTTP visit order")
        check(row["worker"] == (WIDE_BINARY if mode == "old" else DECODE_BINARY), "HTTP worker")
        check(row["answer_sha256"] == hashlib.sha256(ident[:5].encode()).hexdigest(), "wrong reference")
        check(digest(row["payload_sha256"]) and row["payload_sha256"] == visits[i]["payload_sha256"], "HTTP input")
        n = (180029, 44030, 180055, 44056, 180082, 44083)[i]
        cached = (0, 13, 0, 0, 163840, 32768)[i]
        check((row["prompt_tokens"], row["cached"], row["fresh"]) == (n, cached, n - cached), "HTTP reuse")
        check(0 < row["first_s"] <= row["seconds"] and math.isfinite(row["seconds"]), "HTTP times")
    print("18/18 HTTP references correct. The first two follow-ups reread the full prompts in all three modes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="also check the manifest, engine and profile")
    parser.add_argument("--compare", type=Path, help="check a new bench_decode.py JSONL against ordinary 2026.12.5")
    parser.add_argument("--mtp", action="store_true", help="use the 512-token default MTP reference with --compare")
    args = parser.parse_args()
    if args.mtp and not args.compare:
        parser.error("--mtp needs --compare")
    meta = json.loads((DATA / "runs.json").read_text())
    check((meta["engine"], meta["worker"], meta["reference"]) ==
          (DECODE_SOURCE, DECODE_BINARY, WIDE_BINARY), "wrong engine or binary")
    profile = dflash2_profile()
    check((meta["version"], meta["target"], meta["draft"], meta["vocab"]) ==
          ("2026.12.6", "gfx1151", profile["pack_sha256"], profile["vocab_sha256"]), "draft identity")
    check(set(meta["sha256"]) == set(FILES), "incomplete manifest")
    check(len(set(meta["ctest"])) == 10 and meta["selftests"] ==
          ["gdn_parity --selftest", "gr_parity --selftest"], "HIP checks")
    for key in FILES:
        expected = meta["sha256"][key]
        check(hashlib.sha256((DATA / (key + ".jsonl")).read_bytes()).hexdigest() == expected, key + " checksum")
    recorded = load("timing")
    timings(recorded)
    rounds(load("rounds"))
    scores(load("scores"))
    quality(load("quality"))
    reads(load("reads"))
    replay(load("cache"), load("conversations"))
    if args.compare:
        compare([json.loads(l) for l in args.compare.read_text().splitlines()], recorded, args.mtp)
    if args.package:
        root = args.package.resolve()
        identity = package(root)
        if identity["revision"] == "2027.1.1":
            from qwen4_sustain import verify
            verify(args.package)
            return
        check(identity["revision"] == "2026.12.6", "wrong packaged revision")
        print("Verified the 2026.12.6 worker and both launch profiles.")


if __name__ == "__main__":
    main()
