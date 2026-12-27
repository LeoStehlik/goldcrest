"""Run the two attention controls after shape.py, while private traces are available."""

import json
from contextlib import chdir
from pathlib import Path

from bench import checksum, clear, ids_sha
from measure import process, root, scratch, write
from shape import prompts
from state import compare, read_snapshot, same


def control(arm, mode, fixtures):
    standard = json.loads((root / f"shape-{mode}.json").read_text())
    name = f"{arm}-{mode}"
    out = {"binary": checksum(Path(arm) / "probe"), "mode": mode, "arm": arm, "prompts": {}}
    with chdir(arm), process(name, 41, loop=mode == "t2") as (p, ask):
        for label, seq in fixtures.items():
            entry = standard[label]
            assert ids_sha(seq) == entry["prompt_sha256"]
            data = {"prompt_sha256": ids_sha(seq), "inputs": len(seq), "cases": {}, "diff": {}}
            for k in ("full", "1", "16"):
                clear(p)
                split = 0 if k == "full" else len(seq) - int(k)
                d, tokens, row = ask(
                    label + "-" + k, seq, 0, "state", split=split, cache=False, draft=False
                )
                assert (
                    not tokens
                    and not row["reused"]
                    and row["fresh"] == len(seq)
                    and row["finish"] == "prefill"
                )
                ready = d / "ready"
                s = read_snapshot(ready)
                data["cases"][k] = s
                for other in dict.fromkeys(("full", k)):
                    base = scratch / ("shape-" + mode) / (label + "-" + other) / "ready"
                    assert read_snapshot(base) == entry["cases"][other]["snapshot"]
                    data["diff"][k + "-vs-" + other] = compare(ready, base)
                if k == "full":
                    assert same(data["diff"]["full-vs-full"])
                print(
                    name,
                    label,
                    k,
                    "exact vs full / same split",
                    same(data["diff"][k + "-vs-full"]),
                    same(data["diff"][k + "-vs-" + k]),
                    flush=True,
                )
            out["prompts"][label] = data
    write(root / (name + ".json"), out)


if __name__ == "__main__":
    fixtures = prompts()
    for arm in ("separate", "whole"):
        for mode in ("stock", "t2"):
            control(arm, mode, fixtures)
