"""Compare the recorded first-request runs or emit one synthetic request for a new worker."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "2026-12-27-glimmer-ordered-attention" / "records"
WORKER = "d71f9a5952a5189046d24ea5f4d9a9212bd3afaa38c2c4d2a670e1020f18702d"
FINGERPRINT = "0995e1adc507c0b47c9a17834ce78780336b3629235bdfff3a2c0a3715f6b57b"


def check(value, label):
    if not value:
        raise ValueError(label)


def load(name):
    return json.loads((LAB / (name + ".json")).read_bytes())


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def active(obj):
    return tuple(obj[k] for k in ("gdn", "ple", "tail", "pooled", "kv"))


def compare():
    data = json.loads((HERE / "first-read.json").read_bytes())
    arms = data["first"]
    stored = data["replay"]
    records = load("qwen")
    check(set(arms) == {"on0", "off0", "on1", "off1"}, "incomplete first requests")
    for name, row in arms.items():
        enabled = int(name[-1])
        short = name.startswith("on")
        check(
            row["in_sha"] == FINGERPRINT
            and row["worker"] == WORKER
            and row["inputs"] == 4097
            and row["limit"] == 48
            and row["reused"] == 0
            and row["summary"][3] == "0"
            and 0 <= int(row["summary"][1]) <= int(row["summary"][2])
            and int(row["summary"][2]) > 0
            and row["score_count"] == 248320
            and len(row["top"]) == 2
            and row["margin"] > 0
            and row["first_id"] == row["top"][0]
            and len(row["score_sha"]) == 64
            and row["short"] == short
            and row["ckpt"] == enabled,
            name,
        )
        check(
            int(row["state"]["L"]) == 4096 + row["generated"],
            "commit count should exclude the final prediction",
        )
        parts = (
            [[4090, "batched"], [6, "windows" if short else "batched"]]
            if enabled
            else [[4096, "batched"]]
        )
        check(row["checkpoints"] == enabled and row["parts"] == parts, "dispatch")
        if row["numeric"] != "other":
            check(
                row["out_sha"] == digest(load("qwen-input")["answers"][row["numeric"]])
                and row["summary"][0] == "stop",
                "numeric answer",
            )
        else:
            check(row["generated"] == 48 and row["summary"][0] == "length", "limit")
        print(
            name,
            row["parts"],
            row["numeric"],
            row["generated"],
            row["summary"][0],
            row["score_sha"][:12],
        )
    whole, turn = arms["on0"], arms["on1"]
    for field in ("out_sha", "score_sha", "state", "first_id", "generated"):
        check(whole[field] == arms["off0"][field], "unsplit " + field)
    check(
        whole["score_sha"] == records["q4limitdef"]["records"][0]["score_sha"],
        "first unsplit scores",
    )
    earlier = load("qwen-pins")["pin-on-0"]["records"][0]
    check(
        turn["score_sha"] == earlier["score_sha"] and turn["numeric"] == "47", "first turn scores"
    )
    check(whole["numeric"] == arms["off1"]["numeric"] == "other", "output cap")
    check(
        len({row["score_sha"] for row in arms.values()}) == 3
        and len({row["out_sha"] for row in arms.values()}) == 3,
        "distinct paths",
    )
    # These are fingerprints of the worker's populated state. Exclude all
    # tail padding past the committed position, stale page cells and counters.
    for name in ("q4limitdef", "q4limit0", "flash2", "flash22"):
        runs = stored[name]
        inputs = records[name] if name != "flash22" else load("flash22")
        check(set(runs) == {r["key"] for r in inputs["records"]}, name)
        for r in inputs["records"]:
            v = runs[r["key"]]
            check(int(v["L"]) == r["inputs"] - 1 + r["generated"], "commit location " + name)
            check(all(len(t) == 16 and int(t, 16) >= 0 for t in active(v)), "invalid state hash")
        check(runs["ordered-cold"] == runs["ordered-end"], "first vs last")
    for mode in ("on-0", "on-4080", "on-4081", "off-4080", "off-4081"):
        n = int(mode.split("-")[1])
        ref = stored["q4limitdef" if mode.startswith("on") else "q4limit0"]
        check(
            data["onecut"][mode] == ref["ordered-cold" if n == 0 else f"ordered-{4097 - n}-follow"],
            "stored vs first " + mode,
        )
    check(stored["flash2"] == stored["flash22"], "Flash-Next versions")
    sequences = [
        r for d in (load("flash22"), records["flash2"]) for r in d["records"] if r["limit"]
    ]
    check(
        len(sequences) == 10
        and {r["generated"] for r in sequences} == {5}
        and len({r["out_sha"] for r in sequences}) == 1,
        "Flash-Next sequences",
    )
    check(len({r["score_sha"] for r in sequences}) == 4, "Flash-Next first scores")
    scored = [active(v) for k, v in stored["flash2"].items() if not k.endswith("-prefix")]
    check(
        len(scored) == 5 and all(len(set(col)) == 4 for col in zip(*scored)),
        "Flash-Next active state",
    )
    print("Qwen4, five first requests match the corresponding replay controls through completion.")
    print(
        "Flash-Next R2 and R2.2, five identical output sequences but four sets of active state fingerprints in each build."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--emit",
        choices=("0", "1"),
        help="write an isolated worker input with ckpt set to this value",
    )
    args = cli.parse_args()
    words = load("qwen-input")["prompt"]
    check(len(words) == 4097 and digest(words) == FINGERPRINT, "fixture changed")
    if args.emit is not None:
        print(
            f"GEN 48 temperature=0 seed=111 prefill=0 ckpt={args.emit} " + ",".join(map(str, words))
        )
        print("QUIT")
    else:
        compare()
