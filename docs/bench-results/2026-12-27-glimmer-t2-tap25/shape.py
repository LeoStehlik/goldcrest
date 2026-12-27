"""Separate diagnostic prompted by the unequal final rows at prefix length 6,143."""

import json
import os
from pathlib import Path

from bench import checksum, clear, ids_sha, run, tasks, worker
from measure import process, root, scratch, write
from state import compare, read_snapshot

CHECK = {
    "stock": "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791",
    "t2": "8e56e600fb9538fca57d3cab511cad6174bb6e9418b0931d560684ddcb65235b",
}


def prompts():
    ids = json.loads(Path("large.json").read_text())
    assert (
        ids_sha(ids)
        == json.loads(Path(__file__).with_name("ref.json").read_text())["cold"]["prompt_sha256"]
    )
    return {t["name"]: t["ids"] for t in tasks["tasks"]} | {"edge": ids[:6143] + [14755]}


def sweep(mode, tap):
    records = {}
    with process("shape-" + mode, tap, loop=(mode == "t2")) as (p, ask):
        for label, seq in prompts().items():
            data = {}
            folders = {}
            # A reset and cache_prompt=0 before every row. Same 16-token budget.
            for k in ("full", "1", "16", "17"):
                clear(p)
                split = 0 if k == "full" else len(seq) - int(k)
                d, tokens, r = ask(
                    label + "-" + k, seq, 16, "state", split=split, cache=False, draft=True
                )
                assert r["fresh"] == len(seq) and r["reused"] == 0
                folders[k] = d / "ready"
                data[k] = {
                    "split": split,
                    "output_sha256": ids_sha(tokens),
                    "tokens": len(tokens),
                    "snapshot": read_snapshot(d / "ready"),
                }
            differences = {
                name: compare(folders[a], folders[b])
                for name, a, b in [
                    ("full-1", "full", "1"),
                    ("1-16", "1", "16"),
                    ("16-17", "16", "17"),
                    ("17-full", "17", "full"),
                ]
            }
            records[label] = {
                "prompt_sha256": ids_sha(seq),
                "inputs": len(seq),
                "cases": data,
                "diff": differences,
            }
            print(
                label,
                "changed logits",
                [(k, v["logits"]["bit_changes"]) for k, v in differences.items()],
                flush=True,
            )
    write(root / ("shape-" + mode + ".json"), records)


def release(mode):
    # Independent black-box check on released binaries. No probe, no parked restore.
    release = Path(os.environ["T2_PACKAGE"]) / "bin"
    exe = release / ("strata-muse-glimmer-loop" if mode == "t2" else "strata-muse-glimmer")
    digest = checksum(exe)
    assert digest == CHECK[mode]
    results = {}
    with worker(exe, scratch / ("release-" + mode + ".log"), loop=mode == "t2") as (p, info):
        for label, seq in prompts().items():
            clear(p)
            a, full = run(p, label, seq, 16)
            clear(p)
            _, prefix = run(p, "prefix", seq[:-1], 0, cache=True)
            b, single = run(p, label, seq, 16, cache=True, ckpt=False)
            assert full["fresh"] == len(seq) and prefix["fresh"] == len(seq) - 1
            assert single["reused"] == len(seq) - 1 and single["fresh"] == 1
            first = next(
                (i for i in range(max(len(a), len(b))) if a[i : i + 1] != b[i : i + 1]), None
            )
            results[label] = {
                "prompt_sha256": ids_sha(seq),
                "full": full["sha256"],
                "single": single["sha256"],
                "first_changed": first,
                "full_n": len(a),
                "single_n": len(b),
            }
            print(mode, label, "release output matches", a == b, flush=True)
    write(
        root / ("release-" + mode + ".json"), {"binary": digest, "info": info, "results": results}
    )


if __name__ == "__main__":
    for mode in ("stock", "t2"):
        sweep(mode, 41)
        release(mode)
