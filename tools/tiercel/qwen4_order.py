"""Emit the 17 synthetic prefix tests or check the captured greedy decisions offline."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "docs/bench-results/2026-12-28-qwen4-order"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def emit(row):
    ids = row["ids"]
    require(0 < row["keep"] < len(ids), row["name"])
    prompt = ",".join(map(str, ids))
    prime = ",".join(map(str, ids[:row["keep"]]))
    spacer = "GEN 1 ckpt=0 111,21,32,14"
    print(f"GEN {row['cap']} logprobs=5 {prompt}")
    print(spacer)
    print(f"GEN 1 {prime}")
    print(f"GEN {row['cap']} logprobs=5 {prompt}")
    print(spacer)


def verify(rows):
    results = json.loads((DATA / "results.json").read_text())
    require({"stock", "cold", "strict", "no_tail", "halo_exact", "fixed512"} == set(results), "missing run")
    for arm, records in results.items():
        identical = same_scores = same_reference = 0
        times = []
        for row in rows:
            name = row["name"]
            fresh, repeat = records[name]
            expected = hashlib.sha256(str(row["ids"]).encode()).hexdigest()
            require(fresh["prompt"] == repeat["prompt"] == expected, name)
            require(fresh["reuse"] == 0 and 0 <= repeat["reuse"] <= row["keep"], name)
            for x in (fresh, repeat):
                require(0 < len(x["ans"]) == len(x["lp"]) <= row["cap"], name)
                require(all(len(v) == 6 for v in x["lp"]), name)
            identical += fresh["ans"] == repeat["ans"]
            same_scores += fresh["lp"] == repeat["lp"]
            ref = results["stock"][name][0]
            same_reference += all(fresh[k] == ref[k] for k in ("ans", "lp"))
            times.append(repeat["ms"])
            if arm == "cold":
                require(fresh["score_sha"] == repeat["score_sha"] and len(fresh["score_sha"]) == 64, name)
        print(arm, "IDs", identical, "top five", same_scores,
              "stock cold IDs and top five", same_reference, "median repeat ms", median(times))
        if arm in ("strict", "cold"):
            require(sum(records[row["name"]][1]["reuse"] for row in rows) == 552, "lost partial reuse")
            require(identical == same_scores == same_reference == len(rows), "cold replay")
        if arm == "stock":
            require(identical == 10 and same_scores == 0, "missing original discrepancy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="print GEN input for one independent worker")
    rows = [json.loads(line) for line in (DATA / "pairs.jsonl").read_text().splitlines()]
    require(len(rows) == len({row["name"] for row in rows}) == 17, "fixture count")
    if parser.parse_args().emit:
        for row in rows:
            emit(row)
        print("QUIT")
    else:
        verify(rows)


if __name__ == "__main__":
    main()
