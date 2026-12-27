"""Same fixed prompt at long context, two builds in sequence. Never store model text."""

import argparse
import json
import os
from pathlib import Path

from bench import checksum, ids_sha, run, tasks, vitals, worker


def sample(p):
    status = Path("/proc", str(p.pid), "status").read_text().splitlines()
    memory = {
        k: int(line.split()[1])
        for line in status
        for k in ("VmRSS", "VmHWM")
        if line.startswith(k + ":")
    }
    statistics = vitals()
    for dev in Path("/sys/class/drm").glob("card*/device"):
        name = dev / "mem_info_gtt_used"
        if name.exists() and name.is_file() and dev.parent.name[4:].isdigit():
            statistics["gtt"] = int(name.read_text())
            break
    return statistics | memory


reference = tasks["tasks"][1]["ids"]
source = json.loads(Path("large.json").read_text())
assert (
    len(source) == 100088
    and ids_sha(source) == "1c7934071a400347a1d9dd55b1af9f87d37d9fb5b32cf79ced3bd69088a91f81"
)
question = source + reference
assert len(question) == 100346


def go(mode, exe, out, baseline=None):
    os.environ["ORDER"] = mode
    work = out / mode
    work.mkdir()
    report = {"mode": mode, "binary": checksum(exe), "pairs": []}

    def store():
        (work / "runs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    with worker(exe, work / "worker.log", loop=True) as (p, info):
        report.update(info=info, ready=sample(p))
        previous = []
        expected = []

        def ask(label, words, n, **kw):
            ids, r = run(p, label, words, n, cache=True, **kw)
            r.update(vitals=sample(p))
            print(
                mode,
                label,
                r["inputs"],
                r["reused"],
                "pp",
                r["prefill_ms"],
                "decode",
                r["decode_ms"],
                "out",
                len(ids),
                r["sha256"][:8],
                r["accepted"],
                r["offered"],
                flush=True,
            )
            assert r["vitals"]["MemAvailable"] >= 24576 and r["vitals"].get("amdgpu_mC", 0) < 95000
            return ids, r

        for i in range(4):
            drafted = i < 3
            gen, start = ask("generation", question, 513, draft=drafted, ckpt=True)
            assert len(gen) > 16 and start["reused"] == (0 if i == 0 else len(question))
            item = {"drafted": drafted, "generation": start}
            if baseline:
                item["common_ids_with_whole"] = next(
                    (j for j, (a, b) in enumerate(zip(gen, baseline)) if a != b),
                    min(len(gen), len(baseline)),
                )
            report["pairs"].append(item)
            store()
            follow = question + gen + source[701:717]
            resp, hot = ask("live", follow, 8, draft=drafted, ckpt=False)
            fresh, cold = ask("rebuild", follow, 8, draft=drafted, ckpt=False)
            assert (
                hot["fresh"] == 17
                and cold["fresh"] == len(gen) + 16
                and cold["reused"] == len(question)
            )
            assert hot["prompt_sha256"] == cold["prompt_sha256"] and cold["inputs"] == hot[
                "inputs"
            ] == len(follow)
            item.update(
                live=hot,
                rebuild=cold,
                return_equal=resp == fresh and hot["finish"] == cold["finish"],
                id_matches=[a == b for a, b in zip(resp, fresh)],
            )
            if previous:
                item.update(
                    history_equal=gen == previous,
                    first_different_id=next(
                        (k for k, (a, b) in enumerate(zip(gen, previous)) if a != b), None
                    ),
                    rebuild_equal=expected == fresh,
                )
            else:
                previous = gen
                expected = fresh
            store()
            if mode == "whole":
                assert item["return_equal"] and resp == fresh == expected and gen == previous
    report["clean"] = True
    store()
    return previous


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="two-pass worker in the candidate")
    parser.add_argument("original", type=Path, help="two-pass worker from v2026.12.1")
    parser.add_argument("out", type=Path, help="new private results directory")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, exist_ok=False)
    first = go("whole", args.candidate, args.out)
    go("auto", args.original, args.out, first)
