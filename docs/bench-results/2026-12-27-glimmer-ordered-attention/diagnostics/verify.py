#!/usr/bin/env python3
"""Replay the released history and force a mid-draft correction. Private scratch only."""

import argparse
import json
import os
from contextlib import chdir
from pathlib import Path

from bench import clear, ids_sha, tasks
from measure import process, scratch
from state import compare, same

release_ids = "f74a33f2a6a34f4ce0945b291c6712fecc124841c2107a9ced1ae0c0ce500ff6"
data = json.loads(Path("fixtures.json").read_bytes())
base = data["review"]
large = json.loads(Path("large.json").read_bytes())
assert base == tasks["tasks"][1]["ids"] and large[701:717] == data["suffix"]


def values(folder, label):
    for line in (folder / "events").read_text().splitlines():
        if line.startswith(label + " "):
            yield list(map(int, line.split()[1:]))


def parts(folder, label):
    result = {}
    for line in (folder / "events").read_text().splitlines():
        if line.startswith(label + "-"):
            key, n, d = line.split()
            k = key[len(label) + 1 :]
            assert k not in result and int(n) > 0 and len(d) == 64
            result[k] = (int(n), d)
    if label == "row":
        assert all(size == 202048 * 4 for size, _ in result.values())
    else:
        assert set(result) == {"scores", "0", "1", "2"}
    return result


def same_state(a, b, count):
    assert len(parts(a, "row")) == count
    for where in ("start", "row", "end"):
        assert parts(a, where) == parts(b, where), where


def history():
    os.environ["ORDER"] = "auto"
    with chdir("release"), process("source", 41) as (_, ask):
        d, previous, _ = ask("origin", base, 513, "trace", cache=True)
    assert ids_sha(previous) == release_ids, "not the same greedy trajectory"
    batches = list(values(d, "batch"))
    history = []
    for keep, n, *tokens in batches:
        assert 1 <= keep <= n <= 16 and len(tokens) == n
        history.extend(tokens[:keep])
    assert len(batches) == 73 and history == previous[:-1]
    full = base + previous + data["suffix"]
    for lane in ["release", "trial", "singleton"]:
        ordered = lane != "release"
        os.environ["ORDER"] = "whole" if ordered else "auto"
        with chdir("trial" if ordered else "release"), process(lane, 41) as (p, ask):
            schedule = [[1, 1, i] for i in history] if lane == "singleton" else batches
            (scratch / lane / "replay").write_text(
                "".join(" ".join(map(str, row)) + "\n" for row in schedule)
            )
            a, _, _ = ask("forced", base, 0, "replay", cache=True)
            b, out, result = ask("hot", full, 8, "trace", cache=True, ckpt=False)
            assert result["reused"] == 770 and result["fresh"] == 17
            clear(p)
            h, _, _ = ask("committed", full[:-17], 0, "trace", cache=False)
            c, expected, cold = ask("cold", full, 8, "trace", cache=False)
            assert (out == expected) == ordered and cold["reused"] == 0 and len(expected) == 8
            assert (parts(h, "start") == parts(a, "end")) == ordered
            if lane == "release":
                same_state(d, a, 512)
                baseline = c
                continue
            same_state(b, c, 7)
            # Only the ready state and output IDs should match across
            # builds. Their subsequent decode uses different arithmetic.
            assert parts(b, "start") == parts(baseline, "start")
            reference = json.loads((baseline / "record.json").read_bytes())
            assert ids_sha(out) == reference["sha256"]
            assert parts(b, "row") != parts(baseline, "row")
            if lane == "trial":
                trial = a
                continue
            same_state(trial, a, 512)
            for pos in (1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 512):
                ref, _, r = ask(f"anchor-{pos}", base + history[:pos], 0, "trace", cache=False)
                assert not r["reused"]
                assert parts(ref, "start")["scores"] == parts(a, "row")[str(len(base) + pos)]
    print("Fixed-history replay matched the old cold reference.")


def rejection(family, size):
    ids = base if size == len(base) else large[: size - len(base)] + base
    os.environ["ORDER"] = "whole"
    loop = family == "t2"

    def fresh(mode, mode_name, **kwargs):
        with chdir("trial"), process(f"{family}-{size}-{mode}", 41, loop=loop) as (_, ask):
            return ask(mode, ids, 64, mode_name, cache=False, **kwargs)

    normal, expected, _ = fresh("draft", mode_name="trace")
    steps = list(values(normal, "step"))
    i = next(i for i, s in enumerate(steps) if s[1] >= 5 and s[2] >= (s[1] + 1) // 2 and not s[6])
    start, n = steps[i][:2]
    k = (n + 1) // 2
    end = start + k
    ref, target, stats = fresh("target", mode_name="trace", draft=False, capture=end)
    mutant, actual, _ = fresh("mutant", mode_name="force", at=start, replace=k, capture=end)
    assert not stats["offered"] and len(expected) == 64 and target == expected == actual
    [(where, index, old, new)] = values(mutant, "change")
    assert (where, index) == (start, k) and old != new
    changed = list(values(mutant, "step"))
    assert changed[:i] == steps[:i] and changed[i][1:5] == [n, k - 1, k, end]
    assert changed[i][7] > end and changed[i + 1][0] == end
    assert (
        list(values(ref, "next")) == list(values(mutant, "next")) == [[end, expected[end - size]]]
    )
    if loop:
        for stage in ("committed", "next"):
            assert same(compare(ref / stage, mutant / stage))
    same_state(normal, ref, 63)
    same_state(mutant, ref, 63)
    print(f"{family} {size} matched after dropping {changed[i][7] - end} uncommitted rows.")


def long_prompt():
    os.environ["ORDER"] = "whole"
    with chdir("trial"), process("long", 41) as (p, ask):
        query = large + [14755]
        ask("base", large, 0, "trace", cache=True)
        ask("away", large[15000:21144], 0, "off", cache=False)
        b, x, edit = ask("edit", query, 17, "state", cache=True, ckpt=False)
        assert edit["reused"] == 100088 and edit["fresh"] == 1
        assert (
            parts(b, "start")["scores"][1]
            == "68754f6b82b7cd2f3818553cc789d7b55793ceb59a602eb1be82a37c079942e3"
        )
        source = large + base
        _, ids, stats = ask("generate", source, 129, "trace", cache=True)
        assert len(ids) == 129 and stats["reused"] == len(large)
        full = source + ids + data["suffix"]
        hot, a, h = ask("follow", full, 8, "trace", cache=True, ckpt=False)
        reread, expected, r = ask("reread", full, 8, "trace", cache=True, ckpt=False, draft=False)
        assert h["fresh"] == 17 and r["fresh"] == 145 and a == expected
        same_state(hot, reread, 7)
        clear(p)
        cold, y, r = ask("cold", query, 17, "state", cache=False, draft=False)
        assert not r["reused"] and y == x
        same_state(b, cold, 16)
    print("Long prompt, both continuations matched.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", choices=("history", "reject", "long"), nargs="+")
    for item in parser.parse_args().cases:
        if item == "history":
            history()
        elif item == "long":
            long_prompt()
        else:
            for family in ("stock", "t2"):
                for size in (258, 4097):
                    rejection(family, size)
