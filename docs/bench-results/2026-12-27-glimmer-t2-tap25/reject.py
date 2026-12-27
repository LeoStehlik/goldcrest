"""Change one successful proposal before verification. Never edit the target decision."""

import json
import sys
from pathlib import Path

from bench import clear, tasks
from measure import process, root, write
from state import compare, read_snapshot, same


def parse(d):
    steps = []
    changes = []
    arrivals = []
    for line in (d / "events").read_text().splitlines():
        kind, *fields = line.split()
        values = list(map(int, fields))
        if kind == "change":
            changes.append(values)
        elif kind == "next":
            arrivals.append(values)
        else:
            assert kind == "step" and len(values) == 8
            start, n, accepted, kept, end, pending, done, written = values
            assert end == start + kept and 0 <= accepted <= n and kept == accepted + 1 - done
            assert (not steps or steps[-1]["end"] == start) and written >= end
            steps.append(
                {
                    "start": start,
                    "offered": n,
                    "accepted": accepted,
                    "kept": kept,
                    "end": end,
                    "pending": pending,
                    "terminal": bool(done),
                    "written": written,
                }
            )
    return steps, changes, arrivals


def sanitize(s):
    return {k: v for k, v in s.items() if k != "pending"} | {"has_pending": s["pending"] >= 0}


def challenge(tap):
    work = tasks["tasks"][0]
    inp = work["ids"]

    def one(name, limit, mode, **opts):
        with process(f"reject-{tap}-{name}", tap) as (p, ask):
            ask("warm", tasks["warm"], 4)
            clear(p)
            d, tok, stat = ask("trial", inp, limit, mode, **opts)
        steps, mutations, next_tokens = parse(d)
        assert sum(s["accepted"] for s in steps) == stat["accepted"]
        assert sum(s["offered"] for s in steps) == stat["offered"]
        assert all((s["pending"] == -1 or s["pending"] == tok[s["end"] - len(inp)]) for s in steps)
        return (
            d,
            tok,
            {k: v for k, v in stat.items() if not k.endswith("_ms")},
            steps,
            mutations,
            next_tokens,
        )

    _d, clean, r, normal, changes, next_tokens = one("normal", work["limit"], "trace")
    assert not changes and not next_tokens
    assert (
        r["sha256"]
        == json.loads(Path(__file__).with_name("ref.json").read_text())[work["name"]]["sha256"]
    )
    # Select the first naturally correct middle proposal with neighbours and
    # room to observe the following step. No assumption about the draft width.
    eligible = [
        s
        for s in normal
        if s["offered"] >= 5 and s["accepted"] >= (s["offered"] + 1) // 2 and not s["terminal"]
    ]
    assert eligible
    chosen = eligible[0]
    start = chosen["start"]
    mid = (chosen["offered"] + 1) // 2
    cursor = start + mid
    off = cursor - len(inp)
    print("Plan", tap, start, mid, cursor, off, flush=True)
    ref, gold, control, _rs, _, arrivals = one(
        "single", work["limit"], "trace", draft=False, capture=cursor
    )
    assert gold == clean and arrivals == [[cursor, gold[off]]]
    test, observed, row, steps, mut, arr = one(
        "tamper", work["limit"], "force", at=start, replace=mid, capture=cursor
    )
    assert len(mut) == 1 and mut[0][:2] == [start, mid] and mut[0][2] != mut[0][3]
    assert mut[0][2] == gold[off] and arr == arrivals
    i = next(i for i, s in enumerate(steps) if s["start"] == start)
    assert steps[:i] == normal[:i]
    hit = steps[i]
    assert hit["accepted"] == mid - 1 and hit["pending"] == gold[off] and hit["end"] == cursor
    assert steps[i + 1]["start"] == cursor and hit["offered"] == chosen["offered"]
    result = {
        "tap": tap,
        "normal": r,
        "control": control,
        "forced": row,
        "original_step": sanitize(chosen),
        "forced_step": sanitize(hit),
        "forced_index_one_based": mid,
        "num_mutations": len(mut),
        "pending_index_zero_based": off,
        "pending_is_reference_next": hit["pending"] == gold[off],
        "next_anchor_matches_pending": arr == [[cursor, hit["pending"]]],
        "output_matches_control": observed == gold,
        "normal_steps": list(map(sanitize, normal)),
        "forced_steps": list(map(sanitize, steps)),
        "snapshots": {},
        "diff": {},
    }
    for key in ("committed", "next"):
        result["snapshots"][key] = {}
        for source, path in [("control", ref), ("forced", test)]:
            obj = read_snapshot(path / key)
            assert obj["position"] == cursor + (key == "next") and obj["cursor"] == cursor
            result["snapshots"][key][source] = obj
        result["diff"][key] = compare(ref / key, test / key)
    print(
        "commit, next and outputs",
        same(result["diff"]["committed"]),
        same(result["diff"]["next"]),
        observed == gold,
        flush=True,
    )
    # A separate capped run exercises the accepted-but-not-stored terminal token.
    # This can change adaptive verification widths so check the observed step.
    term = None
    for limit in range(2, 18):
        _tpath, seq, trow, tsteps, _, _ = one("cap-" + str(limit), limit, "trace")
        assert seq == gold[:limit]
        if tsteps and tsteps[-1]["terminal"]:
            last = tsteps[-1]
            assert last["accepted"] == last["kept"] and last["end"] == len(inp) + limit - 1
            term = {"cap": limit, "row": trow, "step": sanitize(last)}
            break
    result["terminal"] = term
    print("Terminal case", term["cap"] if term else None, flush=True)
    write(root / f"reject-{tap}.json", result)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        challenge(int(t))
