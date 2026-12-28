"""Recompute the saved Qwen4 single-worker latency and parity experiments."""
import hashlib
import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "docs/bench-results/2026-12-28-qwen4-order"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def compare(file, inputs, arms):
    records = json.loads((DATA / file).read_text())
    require(set(records) == set(arms), file)
    reference = records["released"]["rows"]
    for arm, result in records.items():
        rows = result["rows"]
        require(len(rows) == len(inputs) == len(reference), arm)
        require(len(bytes.fromhex(result["sha256"])) == 32, arm)
        same = [0, 0, 0]
        total = 0
        for row, orig, case in zip(rows, reference, inputs):
            for key, values in row.items():
                prime = key == "prime"
                ids = case["ids"][:case["keep"]] if prime else case["ids"]
                require(len(ids) == values["n"] and (values["ms"] > 0 or (values["ms"] == 0 and values["reuse"] == len(ids) - 1)), case["name"])
                require(values["prompt"] == hashlib.sha256(str(ids).encode()).hexdigest(), case["name"])
                require(0 <= values["reuse"] < len(ids), case["name"])
                require(values["cap"] == (1 if prime else case["cap"]), case["name"])
                if key != "repeat":
                    require(values["reuse"] == 0, case["name"])
                expected = orig["prime" if prime else "cold"]
                require(0 < len(values["ans"]) <= values["cap"], case["name"])
                if "fp32_sha256" in values:
                    require(len(bytes.fromhex(values["fp32_sha256"])) == 32, case["name"])
                for i, field in enumerate(("ans", "lp", "fp32_sha256")):
                    if field not in values and field == "fp32_sha256" and arm == "timing":
                        continue
                    ok = values[field] == expected[field]
                    if key == "repeat":
                        same[i] += ok
                    if arm != "released":
                        require(ok, (arm, key, case["name"], field))
            total += len(row["repeat"]["ans"])
        times = [r["repeat"]["ms"] for r in rows]
        pair = sum(r["prime"]["ms"] + r["repeat"]["ms"] for r in rows)
        print(arm, "n", len(rows), "tokens", total, "matches (IDs, top5, first FP32)",
              same if arm != "timing" else same[:2], "repeat median ms", round(median(times), 2),
              "prime + repeat s", round(pair / 1000, 3))


if __name__ == "__main__":
    pairs = [json.loads(line) for line in (DATA / "pairs.jsonl").read_text().splitlines()]
    compare("latency.json", pairs, ("released", "strict", "aligned160", "narrow", "padded", "timing"))
    compare("variation.json", json.loads((DATA / "variation-inputs.json").read_text()),
            ("released", "pilot160", "padded"))
