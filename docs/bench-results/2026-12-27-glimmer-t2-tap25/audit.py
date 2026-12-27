"""Verify the published records with Python alone, without a model or a GPU."""

import argparse
import hashlib
import json
import statistics
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = "8e56e600fb9538fca57d3cab511cad6174bb6e9418b0931d560684ddcb65235b"
CHECKPOINT = "1e30a760d3b4937a623d75713c6cdb13f6b8e2b89d411e03d21c69abf12ea411"
LOGITS = 202048
FIELDS = {"25.k", "25.v", "41.k", "41.v", "draft0.k", "draft0.v", "logits"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def check_tasks():
    fixture = load(HERE / "tasks.json")
    ref = load(HERE / "ref.json")
    for test in fixture["tasks"]:
        assert digest(test["ids"]) == ref[test["name"]]["prompt_sha256"]
    assert digest(fixture["warm"]) == ref["warm"]["prompt_sha256"]
    return fixture["tasks"], ref


def check_baseline(systems, root):
    data = load(systems)
    run = data["runs"]["local1500"]
    assert run["drafting"] == "off"
    assert run["binary"] == BASELINE and run["adapter"] == CHECKPOINT
    gold = {
        r["label"]: {f: r[f] for f in ("tokens", "sha256", "finish", "prompt_sha256")}
        for r in run["requests"]
    }
    assert gold == load(HERE / "ref.json")
    assert digest(data["reference_ids"]) == gold["cold"]["sha256"]
    assert data["reference_ids"][0] == 14755
    compiled = load(root / "edit-41-100088.json")
    assert digest(data["reference_ids"][1:]) == compiled["runs"]["edit"]["sha256"]
    print("Release target-only records match all seven fixtures and the retrieval continuation.")


def check_timing(root):
    tasks, ref = check_tasks()
    by_arm = {"last": [], "first": []}
    builds = {}
    seen = {}
    for rep, arm in enumerate(("last", "first", "first", "last")):
        data = load(root / "timing" / f"{rep}-{arm}.json")
        assert data["arm"] == arm and data["rep"] == rep
        assert data["binary"] == builds.setdefault(arm, data["binary"])
        assert "passes=2 visits=68" in data["info"] and CHECKPOINT in data["info"]
        assert "drafter=dflash2" in data["info"] and "prompt_lookup=0" in data["info"]
        counters = []
        for test, run in zip(tasks, data["runs"], strict=True):
            assert run["name"] == test["name"]
            assert run["fresh"] == run["inputs"] == len(test["ids"]) and not run["reused"]
            assert 0 < run["tokens"] <= test["limit"]
            assert all(run[k] == v for k, v in ref[run["name"]].items())
            assert 0 <= run["accepted"] <= run["tokens"] <= run["offered"]
            counters.append((run["accepted"], run["offered"]))
        assert counters == seen.setdefault(arm, counters)
        by_arm[arm].extend(data["runs"])
        seconds = sum(r["decode_ms"] for r in data["runs"]) / 1000
        print(f"  {rep} {arm:5}  {seconds:.4f} s decode")
    assert builds["first"] != builds["last"]
    if root == HERE / "records":
        assert builds["last"] == BASELINE
    print("Release-identical last build:", builds["last"] == BASELINE)
    for arm, runs in by_arm.items():
        total = {
            k: sum(row[k] for row in runs)
            for k in ("tokens", "decode_ms", "wall_ms", "accepted", "offered")
        }
        assert total["tokens"] == 2 * 2427
        rate = total["tokens"] * 1000 / total["decode_ms"]
        accepted = total["accepted"] // 2
        offered = total["offered"] // 2
        print(
            f"{arm:5}  {accepted}/{offered} per run, {accepted / offered:.3%}, "
            f"{rate:.3f} tok/s, {total['wall_ms'] / 2000:.4f} s mean wall"
        )


def check_fixed(root):
    tasks, ref = check_tasks()
    pairs = []
    for t in tasks:
        name = t["name"]
        gold = ref[name]
        sets = []
        for tap in (25, 41):
            data = load(root / f"fixed-{tap}-{name}.json")
            assert data["name"] == name and data["sha256"] == gold["sha256"]
            assert data["outputs"] == gold["tokens"]
            traces = data["traces"]
            assert [r["offset"] for r in traces] == list(range(0, gold["tokens"] - 15, 8))
            for r in traces:
                assert r["position"] == len(t["ids"]) + r["offset"]
                assert 0 <= r["matched"] <= 15 and 0 <= r["first_confidence"] <= 1
            sets.append(traces)
        for left, right in zip(*sets, strict=True):
            assert all(left[k] == right[k] for k in ("position", "offset", "prefix_sha256"))
            pairs.append((left, right))
        print(
            f"{name:16} {len(sets[0]):3} windows, matched sums 25/41",
            *(sum(r["matched"] for r in trace) for trace in sets),
        )
    assert len(pairs) == len({x["prefix_sha256"] for x, _ in pairs}) == 300
    assert all(
        x["candidates_sha256"] != y["candidates_sha256"] or x["matched"] == y["matched"]
        for x, y in pairs
    )
    deltas = [a["matched"] - b["matched"] for a, b in pairs]
    if root == HERE / "records":
        assert (sum(x > 0 for x in deltas), deltas.count(0), sum(x < 0 for x in deltas)) == (
            8,
            285,
            7,
        )
        assert sum(x["candidates_sha256"] != y["candidates_sha256"] for x, y in pairs) == 116
        assert [sum(p[i]["matched"] for p in pairs) for i in (0, 1)] == [2082, 2089]
    for i, tap in enumerate((25, 41)):
        counts = [pair[i]["matched"] for pair in pairs]
        print(
            f"visit {tap} mean {statistics.mean(counts):.4f}, total {sum(counts)}, "
            f"first token {sum(x > 0 for x in counts)}/300, full {counts.count(15)}/300, "
            f"mean first confidence {statistics.mean(pair[i]['first_confidence'] for pair in pairs):.6f}"
        )
    print(
        "First longer / same length / last longer:",
        sum(x > 0 for x in deltas),
        deltas.count(0),
        sum(x < 0 for x in deltas),
    )
    print(
        "Different proposed sequences:",
        sum(x["candidates_sha256"] != y["candidates_sha256"] for x, y in pairs),
    )


def diff_fields(record, key, src, dst):
    data = record["diff"][key]
    assert set(src["fields"]) == set(dst["fields"]) == set(data) == FIELDS
    assert src["position"] == dst["position"]
    assert src["rows"] == dst["rows"] == min(src["position"], 2048)
    assert src["ring"] == dst["ring"] == 6144
    for field in FIELDS:
        a, b = src["fields"][field], dst["fields"][field]
        expected = (
            LOGITS
            if field == "logits"
            else src["rows"] * (1024 if field.startswith("draft") else 256)
        )
        assert a["count"] == b["count"] == expected
        assert (a["sha256"] == b["sha256"]) == (data[field]["bit_changes"] == 0)
        assert 0 <= data[field]["bit_changes"] <= expected
    return all(v["bit_changes"] == 0 for v in data.values())


def check_reject(root):
    tasks, ref = check_tasks()
    target = ref[tasks[0]["name"]]
    for tap in (41, 25):
        d = load(root / f"reject-{tap}.json")
        before, forced = d["original_step"], d["forced_step"]
        assert d["tap"] == tap and d["num_mutations"] == 1
        k = d["forced_index_one_based"]
        assert 1 < k < forced["offered"] == before["offered"]
        assert k == (before["offered"] + 1) // 2 and before["accepted"] >= k
        assert before["start"] == forced["start"] and forced["accepted"] == k - 1
        assert forced["has_pending"] and not forced["terminal"]
        assert forced["end"] == forced["start"] + k == forced["start"] + forced["kept"]
        assert forced["end"] == d["pending_index_zero_based"] + d["normal"]["inputs"]
        assert d["pending_is_reference_next"] and d["next_anchor_matches_pending"]
        for key in ("control", "normal", "forced"):
            assert all(d[key][f] == target[f] for f in target)
        assert d["control"]["offered"] == d["control"]["accepted"] == 0
        for key in ("normal", "forced"):
            cursor = d[key]["inputs"]
            for x in d[key + "_steps"]:
                assert x["start"] == cursor and x["end"] == cursor + x["kept"]
                assert x["kept"] == x["accepted"] + 1 - int(x["terminal"])
                cursor = x["end"]
            for count in ("offered", "accepted"):
                assert sum(x[count] for x in d[key + "_steps"]) == d[key][count]
        assert d["output_matches_control"]
        assert before in d["normal_steps"] and forced in d["forced_steps"]
        at = d["forced_steps"].index(forced)
        assert d["forced_steps"][at + 1]["start"] == forced["end"]
        assert d["forced_steps"][:at] == d["normal_steps"][:at]
        states = []
        for label in ("committed", "next"):
            pair = d["snapshots"][label]
            assert pair["control"]["position"] == forced["end"] + int(label == "next")
            states.append(diff_fields(d, label, pair["control"], pair["forced"]))
        assert all(states)
        assert before["written"] >= before["end"]
        assert (
            forced["written"] >= forced["end"]
            and forced["written"] >= forced["start"] + 1 + forced["offered"]
        )
        terminal = d["terminal"]
        assert terminal["step"]["terminal"] and terminal["step"]["has_pending"] is False
        assert terminal["step"]["end"] == terminal["row"]["inputs"] + terminal["cap"] - 1
        assert terminal["step"]["accepted"] == terminal["step"]["kept"]
        print(
            f"visit {tap} reject {k}/{forced['offered']}, committed {forced['end']}, "
            f"furthest write {forced['written']}, exact at commit and next {states}, "
            f"terminal cap {terminal['cap']}"
        )


def check_edits(root):
    for n in (6143, 6144, 6145, 100088):
        d = load(root / f"edit-41-{n}.json")
        assert d["tap"] == 41 and d["prefix"] == n and d["ring"] == 6144
        req, s = d["runs"], d["snapshots"]
        assert len(d["cache"]) == 4 and all(
            "entries=1 " in line and line.endswith("evictions=0") for line in d["cache"]
        )
        assert req["original"]["reused"] == n and req["original"]["fresh"] == 1
        assert s["restored"]["cursor"] == s["base"]["cursor"] == n
        assert s["edit"]["cursor"] == s["edit"]["position"] == n + 1
        assert req["away"]["inputs"] == d["ring"] and req["away"]["reused"] == 0
        assert req["edit"]["reused"] == n and req["edit"]["fresh"] == 1
        assert req["original"]["inputs"] == req["edit"]["inputs"] == n + 1
        assert req["original"]["prompt_sha256"] != req["edit"]["prompt_sha256"]
        assert req["cold"]["reused"] == 0 and req["cold"]["fresh"] == n + 1
        assert req["cold"]["prompt_sha256"] == req["edit"]["prompt_sha256"]
        assert diff_fields(d, "restore", s["base"], s["restored"])
        assert not diff_fields(d, "old_vs_edit", s["original"], s["edit"])
        for f in ("25.k", "25.v", "41.k", "41.v"):
            assert d["diff"]["old_vs_edit"][f]["rows_changed"] == 1
            assert d["diff"]["old_vs_edit"][f]["first_row"] == n
            assert s["base"]["fields"][f] != s["away"]["fields"][f]
        assert s["base"]["fields"]["25.k"] != s["base"]["fields"]["41.k"]
        if n == 100088:
            assert d["base_output_matches_release"] and d["edit_matches_reference_continuation"]
            assert req["base"]["sha256"] == load(HERE / "ref.json")["cold"]["sha256"]
            assert req["base"]["prompt_sha256"] == load(HERE / "ref.json")["cold"]["prompt_sha256"]
        for key in ("cold", "matched"):
            if key not in req:
                continue
            assert req[key]["prompt_sha256"] == req["edit"]["prompt_sha256"]
            assert req[key]["reused"] == 0 and req[key]["split"] == (n if key == "matched" else 0)
            exact = diff_fields(d, key, s["edit"], s[key])
            ids = req[key]["sha256"] == req["edit"]["sha256"]
            if root == HERE / "records":
                assert ids
                if key == "cold" and n in (6143, 100088):
                    assert d["diff"][key]["logits"]["bit_changes"] == LOGITS
                    for f in FIELDS - {"logits"}:
                        assert (
                            d["diff"][key][f]["rows_changed"] == 1
                            and d["diff"][key][f]["first_row"] == n
                        )
                else:
                    assert exact
            if key == "matched":
                assert ids and exact
            if key == "cold" and not exact:
                assert "matched" in req
            print(
                f"{n} {key} exact {exact}, generated IDs equal {ids}, "
                f"logits changed {d['diff'][key]['logits']['bit_changes']}"
            )


def check_shape(root):
    tasks, ref = check_tasks()
    inputs = {x["name"]: (len(x["ids"]), ref[x["name"]]["prompt_sha256"]) for x in tasks}
    inputs["edge"] = (6144, load(root / "edit-41-6143.json")["runs"]["edit"]["prompt_sha256"])
    stock = "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791"
    for mode, build in (("stock", stock), ("t2", BASELINE)):
        probe = load(root / f"shape-{mode}.json")
        released = load(root / f"release-{mode}.json")
        assert released["binary"] == build
        assert "drafter=dflash2" in released["info"]
        assert (CHECKPOINT in released["info"]) == (mode == "t2")
        assert set(inputs) == set(probe) == set(released["results"])
        for task, (n, sha) in inputs.items():
            row, twin = probe[task], released["results"][task]
            assert row["inputs"] == n and row["prompt_sha256"] == twin["prompt_sha256"] == sha
            runs = row["cases"]
            assert set(runs) == {"full", "1", "16", "17"}
            for size, data in runs.items():
                assert data["split"] == (0 if size == "full" else n - int(size))
                s = data["snapshot"]
                assert s["cursor"] == s["position"] == n and s["written"] >= n
                assert 0 < data["tokens"] <= 16
            matches = []
            for key in ("full-1", "1-16", "16-17", "17-full"):
                a, b = key.split("-")
                matches.append(diff_fields(row, key, runs[a]["snapshot"], runs[b]["snapshot"]))
            recurrence = []
            for size, key in (("full", "full"), ("1", "single")):
                assert 0 < twin[key + "_n"] <= 16
                recurrence.append(runs[size]["output_sha256"] == twin[key])
            assert (twin["first_changed"] is None) == (twin["full"] == twin["single"])
            if twin["first_changed"] is not None:
                assert 0 <= twin["first_changed"] < max(twin["full_n"], twin["single_n"])
            assert all(recurrence)
            if root == HERE / "records":
                assert matches == [False, False, False, True]
                assert len({x["output_sha256"] for x in runs.values()}) == 1
                assert all(x["tokens"] == 16 for x in runs.values())
                assert twin["first_changed"] is None
                assert row["diff"]["full-1"]["logits"]["bit_changes"] == LOGITS
            item = row["diff"]["full-1"]["logits"]
            print(
                mode,
                task,
                "exact state in pair order",
                matches,
                "changed scores",
                item["bit_changes"],
                "top1 same",
                item["top1_same"],
                "released first output mismatch (zero based)",
                twin["first_changed"],
                "probe matches releases",
                recurrence,
            )


def check_attention(root):
    fingerprints = {}
    for arm in ("separate", "whole"):
        for mode in ("stock", "t2"):
            reference = load(root / f"shape-{mode}.json")
            replay = load(root / f"{arm}-{mode}.json")
            assert replay["binary"] == fingerprints.setdefault(arm, replay["binary"])
            assert replay["arm"] == arm and replay["mode"] == mode
            assert set(replay["prompts"]) == set(reference)
            identical = aligned = 0
            for name, d in replay["prompts"].items():
                ref = reference[name]
                assert d["inputs"] == ref["inputs"] and d["prompt_sha256"] == ref["prompt_sha256"]
                assert set(d["cases"]) == {"full", "1", "16"}
                for size, snapshot in d["cases"].items():
                    assert snapshot["cursor"] == snapshot["position"] == d["inputs"]
                    ordinary = diff_fields(
                        d, size + "-vs-full", snapshot, ref["cases"]["full"]["snapshot"]
                    )
                    if size == "full":
                        assert ordinary
                        continue
                    aligned += diff_fields(
                        d, size + "-vs-" + size, snapshot, ref["cases"][size]["snapshot"]
                    )
                    identical += ordinary
            if root == HERE / "records":
                assert (identical, aligned) == ((8, 0) if arm == "whole" else (0, 8))
            print(
                f"{mode} / {arm}: {identical}/8 short tails equal ordinary, {aligned}/8 equal original short tail"
            )
    assert len(set(fingerprints.values())) == 2


def check_long_control(root):
    d = load(root / "whole-long.json")
    ref = load(root / "edit-41-100088.json")
    assert d["binary"] == load(root / "whole-t2.json")["binary"]
    assert set(d["runs"]) == {"base", "original", "away", "edit"}
    for label, row in d["runs"].items():
        assert set(row) == {"inputs", "prompt_sha256", "fresh", "reused"}
        assert all(v == ref["runs"][label][k] for k, v in row.items())
    s = d["snapshots"]
    t = ref["snapshots"]
    assert diff_fields(d, "prefix", s["base"], t["base"])
    assert diff_fields(d, "restore", s["base"], s["restored"])
    assert not diff_fields(d, "old_vs_edit", s["original"], s["edit"])
    for key, other in (("cold", "cold"), ("usual", "edit")):
        exact = diff_fields(d, key, s["edit"], t[other])
        if root == HERE / "records":
            assert exact == (key == "cold")
            assert d["diff"][key]["logits"]["bit_changes"] == (0 if key == "cold" else LOGITS)
        print(
            "100K whole control vs",
            key,
            "exact",
            exact,
            "changed scores",
            d["diff"][key]["logits"]["bit_changes"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems", type=Path, help="Path to v2026.12.1 docs/glimmer-t2/systems.json"
    )
    parser.add_argument("--results", type=Path, default=HERE / "records")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O so that all checks execute")
    systems = args.systems or HERE.parent.parent / "glimmer-t2" / "systems.json"
    if args.systems or systems.exists():
        check_baseline(systems, args.results)
    check_timing(args.results)
    check_fixed(args.results)
    check_reject(args.results)
    check_edits(args.results)
    check_shape(args.results)
    check_attention(args.results)
    check_long_control(args.results)


if __name__ == "__main__":
    main()
