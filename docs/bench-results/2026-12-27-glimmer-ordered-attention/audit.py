#!/usr/bin/env python3
"""Verify the paired gfx1151 measurements offline using Python's standard library."""

import hashlib
import json
import struct
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/tiercel"))
import glimmer_loop_check as package
import glimmer_t2_report as ledger

require = package.require
FAMILIES = {"stock": package.STOCK, "t2": package.LOOP}
SAME = ("prompt_sha256", "tokens", "sha256", "finish")


def read(name):
    return json.loads((HERE / "records" / f"{name}.json").read_bytes())


def digest(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}I", *values)).hexdigest()


def same(a, b, fields=SAME):
    return all(a[k] == b[k] for k in fields)


def quick(family, trial):
    f = HERE / "fixtures.json"
    data = json.loads(f.read_bytes())
    tag = "int" if trial else "ref"
    obj = read(f"{tag}-{family}-quick")
    want = package.FIRST_ORDER_DIGESTS if trial else package.DIGESTS
    require(obj["binary_sha256"] == want[FAMILIES[family]], "wrong binary")
    require(obj["fixture_sha256"] == package.sha(f), "fixture mismatch")
    rows = {r["label"]: r for r in obj["runs"]}
    require(len(rows) == len(obj["runs"]) == 34, "incomplete run")
    require(("attention_order=whole" in obj["info"].split()) == trial, "wrong order")
    for r in rows.values():
        require(r["prompt"] == r["fresh"] + r["reused"], "invalid input count")
        require(r["finish"] in ("eos", "length"), "invalid stop")
    checks = []
    failures = []

    def pair(lhs, rhs, reused):
        a, b = rows[lhs], rows[rhs]
        require(a["reused"] == a["offered"] == 0, "bad control")
        require(b["reused"] == reused and same(a, b, ("prompt_sha256", "prompt")), "wrong path")
        checks.append([lhs, rhs])
        if not same(a, b):
            failures.append(rhs)

    sizes = {1617: (1, 16, 17), 2047: (16,), 2048: (17,), 2049: (1, 16), 4097: (1, 16, 17)}
    base = data["ledger"]
    for size, tails in sizes.items():
        ids = base[:-64] + (base[64:1024] * 3)[: size - len(base)] + base[-64:]
        lhs = f"{size}-target"
        require(len(ids) == size and digest(ids) == rows[lhs]["prompt_sha256"], "wrong boundary")
        pair(lhs, f"{size}-draft", 0)
        for t in tails:
            key = f"{size}-{t}"
            head = rows[key + "-head"]
            require(head["reused"] == 0 and head["prompt_sha256"] == digest(ids[:-t]), "bad setup")
            pair(lhs, key + "-warm", size - t)
    g = rows["generate"]
    require(
        g["prompt_sha256"] == digest(data["review"])
        and g["tokens"] == 513
        and g["offered"] > g["accepted"] > 0,
        "generation",
    )
    pair("continuation-target", "continuation", 770)
    require(rows["continuation"]["fresh"] == 17, "extra replay")
    pair("generate-target", "generate", 0)
    require(checks == obj["pairs"] and obj["passed"] == (not failures), "bad verdict")
    expected = (
        ["continuation"]
        if family == "t2"
        else ["1617-16-warm", "2047-16-warm", "2049-16-warm", "continuation"]
    )
    require(failures == ([] if trial else expected), "unexpected control outcome")
    print(f"{tag} {family} {len(checks) - len(failures)}/{len(checks)}", *failures)
    return rows


def ledgers(family, reference, reports):
    arm = "stock" if family == "stock" else "local150"
    base = reference[12252026, "direct", arm]
    entries = read("ledger-" + family)
    require(len(entries) == 72 and set(base) == {r["name"] for r in entries}, "ledger coverage")
    counts = [0, 0, 0]
    for e in entries:
        x = base[e["name"]]
        require(
            same(e, x, ("prompt_sha256",))
            and e["cold_digest"] == x["sha256"]
            and e["cold_right"] == x["right"]
            and e["inputs"] == x["prompt"],
            "ledger anchor",
        )
        counts[0] += x["right"]
        for i, k in enumerate(("release", "trial"), 1):
            r = e[k]
            pins = package.DIGESTS if k == "release" else package.FIRST_ORDER_DIGESTS
            require(r["binary"] == pins[FAMILIES[family]], "ledger worker")
            require(r["fresh"] == 16 and r["reused"] + 16 == x["prompt"], "wrong ledger split")
            changed = not same(r, x, ("sha256", "finish", "tokens"))
            require(
                changed
                == r["changed"]
                == (k == "release" and family == "stock" and e["name"] == "changes-04"),
                "ledger drift",
            )
            require(r["right"] == (x["right"] and not changed), "grade mismatch")
            counts[i] += r["right"]
            if e["name"] == "changes-04":
                q = reports[i - 1]
                require(
                    x["answer"] == x["expected"] == "86"
                    and same(x, q["1617-target"])
                    and same(r, q["1617-16-warm"], ("sha256", "tokens", "finish")),
                    "ledger answer",
                )
    print(f"{family} correct of 72, published fresh / old cached / new cached", *counts)


def compare_records(a, b):
    require(same(a["stats"], b["stats"]), "output mismatch")
    for key in ("start", "rows", "end"):
        require(a[key] == b[key], f"state mismatch at {key}")
    m = a["stats"]
    require(
        [i for i, _ in a["rows"]] == list(range(m["inputs"] + 1, m["inputs"] + m["tokens"])),
        "score coverage",
    )
    for stage in ("start", "end"):
        require(
            set(a[stage]) == {"scores", "0", "1", "2"} and a[stage]["scores"][0] == 202048 * 4,
            "incomplete state",
        )


def history():
    data = read("fixed-history")
    schedule = data["schedule"]
    require(
        len(schedule) == 73
        and all(1 <= n <= k <= 16 for n, k in schedule)
        and list(map(sum, zip(*schedule))) == [512, 973],
        "history schedule",
    )
    x, y = data["release"], data["trial"]
    o = data["origin"]
    require(
        x["output_id_matches"] == [False] * 8 and y["output_id_matches"] == [True] * 8,
        "eight output positions",
    )
    require(o["stats"]["sha256"] == read("ref-t2-quick")["runs"][-1]["sha256"], "old history")
    for part in ("start", "rows", "end"):
        require(o[part] == x["forced"][part], "old replay did not reproduce")
    for obj in (x, y):
        require(
            obj["hot"]["stats"]["reused"] == 770
            and obj["hot"]["stats"]["fresh"] == 17
            and obj["cold"]["stats"]["reused"] == 0,
            "history reuse",
        )
        require(
            obj["committed"]["stats"]["inputs"] == 770 and obj["committed"]["stats"]["reused"] == 0,
            "history checkpoint",
        )
    require(
        all(x["forced"]["end"][k] != x["committed"]["start"][k] for k in ("scores", "0", "1", "2")),
        "missing negative control",
    )
    require(x["hot"]["stats"]["sha256"] != x["cold"]["stats"]["sha256"], "missing old drift")
    require(
        y["forced"]["end"] == y["committed"]["start"] == x["committed"]["start"], "state at 770"
    )
    # The published release starts from the same fresh state, then takes
    # its old decode path. After this point only token IDs match across builds.
    require(
        y["hot"]["start"] == x["cold"]["start"] and same(y["hot"]["stats"], x["cold"]["stats"]),
        "published fresh read",
    )
    require(
        all(a[1] != b[1] for a, b in zip(y["hot"]["rows"], x["cold"]["rows"], strict=True))
        and y["hot"]["end"] != x["cold"]["end"],
        "old decode unexpectedly matched",
    )
    compare_records(y["hot"], y["cold"])
    step = read("one-row")
    require(
        step["probe"] == y["diagnostic"] and step["control"] == o["stats"]["sha256"],
        "one-row provenance",
    )
    for k in ("start", "rows", "end"):
        require(step["run"][k] == y["forced"][k], "single-row replay")
    baseline = dict(x["forced"]["rows"])
    ordered = dict(y["forced"]["rows"])
    require(sorted(baseline) == sorted(ordered) == list(range(259, 771)), "missing rows")
    require(
        [q["index"] for q in step["samples"]]
        == [1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 512],
        "anchors",
    )
    for q in step["samples"]:
        at = 258 + q["index"]
        require(
            q["score"] == ordered[at] and q["old_matches"] == (q["score"] == baseline[at]),
            "bad anchor",
        )
    print(
        "Fixed history, 73 batches vs 512 single-row steps, 12 fresh anchors, 8 output IDs matched"
    )


def rejected():
    for family in FAMILIES:
        for n in (258, 4097):
            obj = read(f"rejection-{family}-{n}")
            base, draft, mutant = [obj[k] for k in ("target", "draft", "mutant")]
            require(
                base["stats"]["inputs"] == n
                and base["stats"]["tokens"] == 64
                and base["stats"]["offered"] == 0
                and obj["token_changed"],
                "draft control",
            )
            compare_records(base, draft)
            compare_records(base, mutant)
            i = next(i for i, row in enumerate(draft["steps"]) if row["at"] == obj["position"])
            before = draft["steps"][i]
            after = mutant["steps"][i]
            k = obj["forced_index"]
            require(
                before["accepted"] >= k > 1
                and after["offered"] == before["offered"]
                and mutant["steps"][:i] == draft["steps"][:i],
                "did not disturb an accepted token",
            )
            require(
                after["accepted"] == k - 1
                and after["kept"] == k
                and after["has_pending"]
                and after["end"] == obj["position"] + k == mutant["steps"][i + 1]["at"]
                and after["written"] - after["end"] == obj["stale"] > 0,
                "rejection coverage",
            )
            if family == "t2":
                require(obj["evidence"] == {"committed": True, "next": True}, "rejection cursor")
    print("Forced rejections, 4/4 matched target-only on IDs, 63 score rows and final state")


def long_read():
    obj = read("long")
    old = obj["previous"]
    require(old["old_cold"]["fields"] == old["edit"]["fields"], "published cold anchor")
    require(
        old["old_return"]["fields"]["logits"] != old["old_cold"]["fields"]["logits"]
        and obj["bit_changes"] == {"edit": 0, "old_return": 202048},
        "100K control",
    )
    f = obj["evidence"]
    for k, r in {
        "base": 0,
        "edit": 100088,
        "cold": 0,
        "generate": 100088,
        "follow": 100474,
        "reread": 100346,
    }.items():
        require(f[k]["stats"]["reused"] == r, f"wrong restore for {k}")
    require(
        f["edit"]["stats"]["fresh"] == 1
        and f["generate"]["stats"]["tokens"] == 129
        and f["follow"]["stats"]["fresh"] == 17
        and f["reread"]["stats"]["fresh"] == 145,
        "long tests",
    )
    require(
        f["edit"]["start"]["scores"][1] == old["edit"]["fields"]["logits"]["sha256"], "logit anchor"
    )
    compare_records(f["edit"], f["cold"])
    compare_records(f["follow"], f["reread"])
    print("100,089 warm vs fresh, and 100,491 live vs 145-row reread, matched")


def other_models():
    data = read("qwen")
    fixture = read("qwen-input")
    baseline = digest(fixture["prompt"])
    require(set(data) == {"q4v4", "q4target2", "q4limitdef", "q4limit0", "flash2"}, "model arms")
    for name, value in data.items():
        recorded = {i["key"][8:]: i for i in value["records"] if i["limit"]}
        first = recorded["cold"]
        require({"16-follow", "17-follow", "129-follow", "end"} <= set(recorded), "missing split")
        for key in ("16-follow", "17-follow", "129-follow"):
            row = recorded[key]
            if name != "flash2":
                require(
                    row["out_sha"] == digest(fixture["answers"][row["numeric"]]), "numeric answer"
                )
        for k, r in recorded.items():
            n = int(k.split("-")[0]) if k.endswith("-follow") else None
            require(
                r["inputs"] == 4097 and r["in_sha"] == baseline and r["first_matches"],
                "Qwen prompt",
            )
            require(r["reused"] == (4097 - n if n else 0), "Qwen reuse")
            require(
                (r["score_sha"] != first["score_sha"]) == bool(n) == bool(r["changed"]),
                "Qwen scores",
            )
            if not n or name == "flash2":
                require(same(r, first, ("out_sha", "generated")), "Qwen control IDs")
            elif n in (16, 17, 129):
                require(
                    r["numeric"] == ("47" if n == 16 and name != "q4limit0" else "86"),
                    "Qwen result",
                )
    require(
        data["q4limit0"]["knobs"]["--short-read"] == "0"
        and data["q4v4"]["mtp"]
        and not data["q4target2"]["mtp"]
        and data["flash2"]["loop_vheads"] == "tiled",
        "Qwen config",
    )
    for key in ("cold", "16-follow", "17-follow", "129-follow", "end"):
        a, b = (
            next(v for v in data[k]["records"] if v["key"] == "ordered-" + key)
            for k in ("q4v4", "q4target2")
        )
        require(same(a, b, ("in_sha", "out_sha", "score_sha", "reused")), "MTP control")
    print("Qwen4 changed answers at a 16-row tail. Flash-Next retained its five IDs.")


def replay_times():
    records = read("fixed-timings")
    history = read("fixed-history")
    for mode in ("auto", "whole"):
        times = []
        correct = 0
        for arm in ("A", "B"):
            row = records[f"timed-replay-{mode}-{arm}"]
            require(
                row["ready"]["binary"] == history["trial"]["diagnostic"]
                and "attention_order=" + mode in row["ready"]["info"].split(),
                "replay control",
            )
            require(
                row["previous"] == history["origin"]["stats"]["sha256"]
                and row["batches"] == 73
                and row["rows"] == 512
                and row["cold"]["reused"] == 0
                and len(row["hot"]) == 3,
                "bad replay",
            )
            cold = row["cold"]
            require(same(cold, history["release"]["cold"]["stats"]), "fresh recheck")
            for r in row["hot"]:
                require(
                    r["prompt_sha256"] == cold["prompt_sha256"]
                    and r["fresh"] == 17
                    and r["reused"] == 770
                    and r["tokens"] == 8,
                    "timed replay",
                )
                correct += same(r, cold)
                times.append(r["prefill_ms"])
        require(correct == (6 if mode == "whole" else 0), "fixed history result")
        print(
            f"Same history {mode}, {correct}/6 matched, median {median(times):.3f} ms "
            f"({min(times):.3f} to {max(times):.3f})"
        )


def get_runs(tag, run, mode):
    require(run["clean"] and run["mode"] == mode, "incomplete " + tag)
    info = set(run["info"].split())
    require(
        {
            "state_bytes=1159725056",
            "weight_bytes=16246360064",
            "drafter=dflash2",
            "loop_sha256=" + package.ADAPTER,
            "visits=68",
        }
        <= info,
        "worker profile",
    )
    if mode in ("auto", "whole"):
        require(
            "attention_order=" + mode in info
            and run["binary"] == package.FIRST_ORDER_DIGESTS[package.LOOP],
            "candidate",
        )
    elif mode == "original":
        require(run["binary"] == package.DIGESTS[package.LOOP], "release")
    elif mode == "replay":
        require("match_cold=1" in info, "replay")
    result = {}
    for s in run["runs"]:
        groups = {r["name"]: r for r in s["samples"]}
        require(len(groups) == len(s["samples"]), "missing sample")
        result[s["label"]] = groups
        if s["label"] == "anchor":
            continue
        n, k = map(int, s["label"].split("-"))
        head, hot, cold = (groups[k] for k in ("generation", "return", "cold"))
        require(
            head["inputs"] == n and head["tokens"] == k + 1 and head["reused"] == 0,
            "generation " + tag,
        )
        require(
            cold["reused"] == 0
            and hot["inputs"] == cold["inputs"] == n + k + 17
            and hot["reused"] == (n if mode == "replay" else n + k)
            and hot["fresh"] + hot["reused"] == cold["fresh"]
            and hot["prompt_sha256"] == cold["prompt_sha256"],
            "invalid contrast",
        )
        require(same(hot, cold) == s["equal"], "false label")
        if mode in ("whole", "replay"):
            require(s["equal"], "follow-up mismatch")
    return result


def short_times():
    data = read("timings")
    totals = {}
    for label, mode, arms in [
        ("reference", "original", "ABC"),
        ("default", "auto", "A"),
        ("replay", "replay", "ABC"),
        ("candidate", "whole", "ABC"),
    ]:
        rows = []
        for arm in arms:
            key = label + "-" + arm
            r = get_runs(key, data[key], mode)["258-512"]
            series = "int" if mode == "whole" else "ref"
            original = next(
                t for t in read(series + "-t2-quick")["runs"] if t["label"] == "generate"
            )
            require(same(r["generation"], original), "different history")
            require(
                same(r["return"], r["cold"]) == (mode in ("whole", "replay")), "unexpected outcome"
            )
            rows.append(r)
        decode = median(r["generation"]["decode_ms"] for r in rows)
        pp = median(r["return"]["prefill_ms"] for r in rows)
        wall = median(r["return"]["wall_ms"] for r in rows)
        total = median(r["generation"]["wall_ms"] + r["return"]["wall_ms"] for r in rows)
        print(
            f"{mode} n={len(rows)}, median decode {decode:.1f}, fresh processing {pp:.2f}, "
            f"8-token reply {wall:.1f}, both requests {total:.1f} ms"
        )
        totals[mode] = total
    print(f"Both turns, whole vs replay {totals['whole'] - totals['replay']:+.1f} ms")


def long_times():
    data = read("timings")
    for key, mode in [("range-A", "auto"), ("range-B", "whole")]:
        table = get_runs(key, data[key], mode)
        anchor = table["anchor"]
        readback = anchor["read"]
        require(
            readback["fresh"] == 100088
            and not readback["reused"]
            and anchor["away"]["fresh"] == 6144,
            "long prefill",
        )
        for label in ("away-return", "draft", "draft-2", "plain"):
            row = anchor[label]
            require(
                same(row, read("long")["stats"]["cold"])
                and row["reused"] == 100088
                and row["fresh"] == 1,
                "long draft check",
            )
            require((row["offered"] == 0) == (label == "plain"), "draft toggle")
        pp = median(anchor[t]["prefill_ms"] for t in ("away-return", "draft", "draft-2"))
        dec = median(anchor[t]["decode_ms"] for t in ("away-return", "draft", "draft-2"))
        print(
            f"{mode} 100K prefill {readback['prefill_ms'] / 1000:.2f} s, "
            f"one row {pp:.1f} ms, 17 tokens with drafting {dec:.1f} ms, "
            f"without {anchor['plain']['decode_ms']:.1f} ms"
        )


def check_default(family, ref):
    data = read("default-" + family + "-quick")
    require(
        "attention_order=auto" in data["info"].split()
        and data["binary_sha256"] == package.FIRST_ORDER_DIGESTS[FAMILIES[family]],
        "default order",
    )
    require(
        data["failures"] == read(f"ref-{family}-quick")["failures"]
        and not data["passed"]
        and len(data["runs"]) == 34,
        "negative control",
    )
    require(set(ref) == {r["label"] for r in data["runs"]}, "coverage changed")
    for r in data["runs"]:
        require(
            same(r, ref[r["label"]], SAME + ("fresh", "reused", "prompt")),
            "automatic output changed",
        )


def tool_result():
    data = read("tool-result")
    require(set(data) == set(FAMILIES), "missing HTTP results")
    first = ("lookup", "live-result", "corrected", "fresh-result")
    last = ("fresh-correction", "lookup-again", "second-live-result")
    for f, target in FAMILIES.items():
        doc = data[f]
        require(
            doc["worker"] == package.FIRST_ORDER_DIGESTS[target]
            and doc["order"] == "whole"
            and doc["effort"] == "xhigh"
            and doc["model"] == package.TARGET + ("-loop2" if f == "t2" else "")
            and doc["exact_visible_answers"] is True,
            "HTTP worker or launch mode",
        )
        calls = doc["calls"]
        require(tuple(row["label"] for row in calls) == first + last, "HTTP sequence")
        for i, row in enumerate(calls):
            lookup = i in (0, 5)
            if lookup:
                code = ""
            else:
                code = "DART-4617" if i in (1, 3) else "ROCK-8517"
            require(
                row["text_sha256"] == hashlib.sha256(code.encode()).hexdigest()
                and row["finish"]
                == row["api_finish_reason"]
                == ("tool_calls" if lookup else "stop")
                and row["prompt_tokens"] == (2052 if lookup else 2109)
                and row["cached_tokens"] == (2076 if i in (1, 6) else 0)
                and row["output_limit"] == 512
                and 0 < row["output_count"] == row["generated_tokens"] < 512,
                f"HTTP answer or reuse {f} at {i}",
            )
        require(
            all(
                calls[i]["generated_tokens"] == calls[j]["generated_tokens"]
                for i, j in ((0, 5), (1, 3), (2, 4), (6, 4))
            ),
            "HTTP token counts",
        )
    print("Both HTTP workers returned both catalogue codes. Each edit read all 2109 IDs.")


def builds():
    reports = read("build")
    names = {
        "muse." + name
        for name in (
            "attention_wave",
            "attention_stage",
            "attention_order",
            "input",
            "cache_decode",
            "cache_gdsf",
            "config",
            "draft_policy",
            "weights",
            "projection",
            "attention",
            "executor",
            "drafter",
            "vision_encoder",
        )
    }
    for family, binary in FAMILIES.items():
        report = reports[family]
        require(
            report["clean_worker"] == report["tested_worker"] == package.FIRST_ORDER_DIGESTS[binary]
            and report["checked_out"] == "27fc6ffe2666bcdbf0fe947b776d185b86ff8d6d"
            and set(report["ctest_passed_seconds"]) == names
            and (report["exact_comparisons"], report["exact_values"]) == (295, 60719104),
            "rebuild or GPU tests",
        )
    print("Both clean builds matched the measured executables, 14/14 GPU suite tests each.")


def long_workload():
    trials = read("long-workload")
    source = read("long")["evidence"]["generate"]["stats"]
    require(set(trials) == {"auto", "whole"}, "incomplete long workload")
    reference = trials["whole"]["pairs"][0]["generation"]
    for mode, t in trials.items():
        binary = (package.DIGESTS if mode == "auto" else package.FIRST_ORDER_DIGESTS)[package.LOOP]
        info = set(t["info"].split())
        require(
            t["binary"] == binary
            and t["mode"] == mode
            and t["clean"] is True
            and {
                "passes=2",
                "visits=68",
                "drafter=dflash2",
                "loop_sha256=" + package.ADAPTER,
                "state_bytes=1159725056",
                "weight_bytes=16246360064",
            }
            <= info
            and ("attention_order=whole" in info) == (mode == "whole"),
            "long workload worker",
        )
        jobs = t["pairs"]
        require([j["drafted"] for j in jobs] == [True, True, True, False], "draft schedule")
        for i, j in enumerate(jobs):
            out, hot, cold = (j[key] for key in ("generation", "live", "rebuild"))
            n = out["tokens"]
            require(
                out["prompt_sha256"] == source["prompt_sha256"]
                and out["inputs"] == 100346
                and out["reused"] == (100346 if i else 0)
                and out["fresh"] + out["reused"] == 100346
                and 16 < n <= 513
                and out["finish"] in ("eos", "length")
                and (out["offered"] > 0) == j["drafted"],
                "long generation",
            )
            require(
                hot["inputs"] == cold["inputs"] == 100346 + n + 16
                and hot["prompt_sha256"] == cold["prompt_sha256"]
                and hot["reused"] == 100346 + n - 1
                and hot["fresh"] == 17
                and cold["reused"] == 100346
                and cold["fresh"] == n + 16,
                "long reuse contrast",
            )
            require(
                0 < min(hot["tokens"], cold["tokens"]) == len(j["id_matches"])
                and j["return_equal"] == same(hot, cold)
                and (hot["sha256"] == cold["sha256"])
                == (hot["tokens"] == cold["tokens"] and all(j["id_matches"])),
                "long continuation",
            )
            if mode == "whole":
                require(
                    n == 513
                    and out["finish"] == "length"
                    and j["return_equal"]
                    and hot["tokens"] == 8
                    and same(reference, out)
                    and same(jobs[0]["live"], hot),
                    "whole order at 100K",
                )
            else:
                require(
                    n == 408
                    and out["finish"] == "eos"
                    and j["return_equal"]
                    and hot["tokens"] == 8
                    and same(out, jobs[0]["generation"]),
                    "automatic long run",
                )
                matched = j["common_ids_with_whole"]
                require(matched == 3, "recorded divergence changed")
                require(
                    0 <= matched <= min(n, reference["tokens"])
                    and (matched == n == reference["tokens"])
                    == (out["sha256"] == reference["sha256"]),
                    "first difference between free trajectories",
                )
            if i:
                require(
                    j["history_equal"] == same(out, jobs[0]["generation"], ("tokens", "sha256"))
                    and j["rebuild_equal"] == same(cold, jobs[0]["rebuild"], ("tokens", "sha256")),
                    "long repeats",
                )

        def med(key, field, jobs=jobs):
            return median(row[key][field] for row in jobs[:3])

        print(
            f"{mode} on 100346 IDs, {sum(row['return_equal'] for row in jobs)}/4 replies match reread. "
            f"Drafted history {med('generation', 'decode_ms') / 1000:.3f} s vs one target-only read "
            f"{jobs[-1]['generation']['decode_ms'] / 1000:.3f} s. "
            f"Live prefill {med('live', 'prefill_ms'):.2f} ms vs reread {med('rebuild', 'prefill_ms'):.2f} ms"
        )


def no_restore():
    qwen = read("qwen")
    fixture = read("qwen-input")
    words, answers = fixture["prompt"], fixture["answers"]
    require([i for i, t in enumerate(words) if t == 248045] == [0, 4090], "Qwen turn positions")
    require(answers["47"][0] == 19 and answers["86"][0] == 23, "Qwen first-digit IDs")
    data = read("qwen-pins")
    positions = {
        "pin-on-0": ([4090], "47"),
        "pin-on-4081": ([4081], "47"),
        "pin-on-4080": ([4080], "86"),
        "pin-off-4081": ([4081, 9, 6], "86"),
        "pin-off-4080": ([4080, 10, 6], None),
    }
    require(set(data) == set(positions), "pin experiment incomplete")
    saved = qwen["q4limitdef"]
    for k, obj in data.items():
        cuts, number = positions[k]
        pin = int(k.split("-")[-1])
        cfg = obj["knobs"]
        (row,) = obj["records"]
        require(
            row["key"] == "pinned"
            and row["in_sha"] == digest(words)
            and row["inputs"] == 4097
            and not row["reused"]
            and row["first_matches"]
            and row["score_count"] == 248320
            and row["limit"] == 48
            and obj["worker"] == saved["worker"]
            and not obj["mtp"]
            and obj["pin"] == pin
            and cfg["--prompt-cache"] == "3"
            and obj["cache_short_prefix"] == "0"
            and obj["batch_counts"] == cuts
            and obj["checkpoints"] == 1 + bool(pin)
            and ("-off-" in k) == (cfg.get("--short-read") == "0"),
            "Qwen fresh split " + k,
        )
        require(row["numeric"] == number, "Qwen outcome " + k)
        if number is not None:
            require(row["out_sha"] == digest(answers[number]), "Qwen answer IDs")
        else:
            require(row["generated"] == 48 and row["summary"][0] == "length", "Qwen cap")
        if pin and "-on-" in k:
            stored = next(r for r in saved["records"] if r["key"] == f"ordered-{4097 - pin}-follow")
            require(
                same(row, stored, ("in_sha", "out_sha", "score_sha", "first_id", "generated"))
                and stored["reused"] == pin,
                "pin vs restored",
            )
            require(
                round(row["first_digit_8_minus_4"], 3) == (2.338 if pin == 4080 else -0.433),
                "Qwen digit margin",
            )
    print(
        "Qwen4, first request with reuse zero. Cuts at 4080 and 4081 replicated both cached scores and IDs."
    )


def controls():
    qwen = read("qwen")
    older = qwen["flash2"]
    newer = read("flash22")
    require(
        newer["worker"] == "6f0a25857de7fddeff3e8acf1cb9e3cc46305cdb96b4396fd3da04c110dd4c54"
        and older["worker"] == "bd978cd973f1829beaee11bb023973a2272dcf16e9c84e29dfd621d2ee2934a5"
        and same(older, newer, ("knobs", "mtp", "loop_vheads"))
        and len(older["records"]) == len(newer["records"]) == 8,
        "Flash-Next versions",
    )
    for a, b in zip(older["records"], newer["records"]):
        require(
            same(a, b, ("key", "inputs", "in_sha", "limit", "reused", "out_sha", "generated"))
            and a["summary"][0] == b["summary"][0],
            "Flash-Next R2.2 request",
        )
        if a["limit"]:
            require(
                b["first_matches"]
                and b["score_count"] == 248320
                and same(a, b, ("score_sha", "first_id")),
                "Flash-Next R2.2 scores",
            )

    sample = read("qwen-onecut")
    require(
        set(sample)
        == {
            "onecut-on-0",
            "onecut-on-4080",
            "onecut-on-4081",
            "onecut-off-4080",
            "onecut-off-4081",
        },
        "missing Qwen4 single cut",
    )
    for key, data in sample.items():
        pin = int(key.split("-")[-1])
        cfg = data["knobs"]
        short = "-on-" in key
        saved = qwen["q4limitdef" if short else "q4limit0"]
        cut = f"ordered-{4097 - pin}-follow" if pin else "ordered-cold"
        (match,) = [r for r in saved["records"] if r["key"] == cut]
        (row,) = data["records"]
        trace = [[pin or 4096, "batched"]]
        if pin:
            trace.append([4096 - pin, "windows" if short else "batched"])
        require(
            data["worker"] == saved["worker"]
            and not data["mtp"]
            and data["pin"] == pin
            and data["checkpoints"] == int(bool(pin))
            and data["cache_short_prefix"] == "0"
            and cfg["--prompt-cache"] == "3"
            and cfg["--suffix-draft"] == "0"
            and cfg["--turn-token"] == "-1"
            and (cfg.get("--short-read") != "0") == short
            and data["parts"] == trace,
            "Qwen4 single-cut dispatch " + key,
        )
        require(
            not row["reused"]
            and row["summary"][1:3] == ["0", "0"]
            and row["first_matches"]
            and row["score_count"] == 248320
            and row["summary"][0] == match["summary"][0]
            and same(
                match,
                row,
                ("inputs", "limit", "in_sha", "score_sha", "out_sha", "first_id", "generated"),
            ),
            "Qwen4 single vs saved " + key,
        )
    print(
        "Qwen4, five first requests without the turn cut or any drafting. All first scores and outputs matched the corresponding controls."
    )
    print("Flash-Next R2.2 reproduced all five first-score vectors and output sequences from R2.")


def main():
    builds()
    reference = ledger.read(ledger.DATA)
    for f in FAMILIES:
        reports = [quick(f, t) for t in (False, True)]
        ledgers(f, reference, reports)
        check_default(f, reports[0])
        require(
            reports[0]["generate"]["sha256"] != reports[1]["generate"]["sha256"],
            "the free-running history changed in these captures",
        )
    tool_result()
    history()
    rejected()
    long_read()
    other_models()
    no_restore()
    controls()
    replay_times()
    short_times()
    long_times()
    long_workload()
    sys.path.insert(0, str(HERE))
    from medium import check_medium

    check_medium()


if __name__ == "__main__":
    main()
