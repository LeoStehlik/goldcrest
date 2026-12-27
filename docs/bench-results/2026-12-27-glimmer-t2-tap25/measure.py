"""Run the isolated v2026.12.1 test executable. No raw outputs go in the public report."""

import contextlib
import json
import os
import sys
from pathlib import Path

from bench import checksum, clear, ids_sha, run, tasks, vitals, worker

root = Path(os.environ.get("TEST_OUT", "lab")).resolve()
root.mkdir(exist_ok=True)
scratch = root / "private"
scratch.mkdir(mode=0o700, exist_ok=True)


def write(path, d):
    with path.open("x") as out:
        json.dump(d, out, indent=2, allow_nan=False)
        out.write("\n")


@contextlib.contextmanager
def process(name, tap, *, loop=True):
    work = scratch / name
    work.mkdir(mode=0o700)
    env = {"TAP_SCRATCH": str(work), "TAP_VISIT": str(tap)}
    agent = Path("probe").resolve()
    with worker(agent, work / "stderr", env, loop=loop) as (p, info):
        write(
            work / "start.json",
            {"tap": tap, "info": info, "binary": checksum(agent), "vitals": vitals()},
        )

        def ask(key, ids, limit, mode="off", split=0, at=0, replace=0, capture=0, **opts):
            (work / "control").write_text(f"{key} {mode} {split} {at} {replace} {capture}\n")
            tokens, row = run(p, key, ids, limit, **opts)
            d = work / key
            write(d / "record.json", row)
            write(d / "output.json", tokens)
            print(
                name,
                key,
                "fresh",
                row["fresh"],
                "reused",
                row["reused"],
                "out",
                len(tokens),
                row["sha256"][:12],
                flush=True,
            )
            return d, tokens, row

        yield p, ask


def fixed(tap):
    reference = json.loads(Path(__file__).with_name("ref.json").read_text())
    rows = []
    with process("fixed-" + str(tap), tap) as (p, ask):
        ask("warm", tasks["warm"], 4)
        clear(p)
        for t in tasks["tasks"]:
            n = t["name"]
            size = reference[n]["tokens"]
            d, gold, row = ask(n, t["ids"], t["limit"], "fixed", at=size, draft=False)
            assert row["sha256"] == reference[n]["sha256"] and len(gold) == size
            assert row["offered"] == row["accepted"] == 0
            stats = []
            for line in (d / "events").read_text().splitlines():
                kind, at, pos, *rest = line.split()
                at = int(at)
                assert kind == "probe" and len(rest) == 30 and int(pos) == len(t["ids"]) + at
                ids = list(map(int, rest[:15]))
                prob = list(map(float, rest[15:]))
                assert all(0 <= c <= 1 for c in prob)
                prefix = gold[: at + 1]
                truth = gold[at + 1 : at + 16]
                assert len(truth) == 15
                kept = next((i for i in range(15) if ids[i] != truth[i]), 15)
                stats.append(
                    {
                        "offset": at,
                        "position": int(pos),
                        "prefix_sha256": ids_sha(t["ids"] + prefix),
                        "candidates_sha256": ids_sha(ids),
                        "first_confidence": prob[0],
                        "matched": kept,
                    }
                )
            assert [r["offset"] for r in stats] == list(range(0, size - 15, 8))
            print(n, len(stats), sum(x["matched"] for x in stats), flush=True)
            rows.append({"name": n, "outputs": size, "sha256": row["sha256"], "traces": stats})
            write(root / f"fixed-{tap}-{n}.json", rows[-1])


if __name__ == "__main__":
    for t in sys.argv[1:]:
        fixed(int(t))
