"""One edited row, natural and aligned cold controls. Inspect live rows only."""

import json
import sys
from pathlib import Path

import numpy as np

from bench import checksum, ids_sha
from measure import process, root, write


def read_snapshot(path):
    n, cursor, written, ring = map(int, (path / "meta").read_text().split())
    obj = {
        "position": n,
        "cursor": cursor,
        "written": written,
        "ring": ring,
        "rows": min(2048, n),
        "fields": {},
    }
    assert ring > 2048 and written >= n
    for name in ("25.k", "25.v", "41.k", "41.v", "draft0.k", "draft0.v", "logits"):
        buf = np.fromfile(path / name, dtype="<f4" if name == "logits" else "<f2")
        width = 8 if name.startswith("draft0") else 2
        expected = 202048 if name == "logits" else min(n, 2048) * width * 128
        assert np.isfinite(buf).all() and buf.size == expected and np.any(buf)
        obj["fields"][name] = {"count": len(buf), "sha256": checksum(path / name)}
        if name == "logits":
            ids = np.argsort(buf)[-2:][::-1]
            obj["margin"] = float(buf[ids[0]] - buf[ids[1]])
    for lane in ("k", "v"):
        assert obj["fields"][f"25.{lane}"] != obj["fields"][f"41.{lane}"]
    return obj


def compare(a, b):
    ca = read_snapshot(a)
    cb = read_snapshot(b)
    assert ca["position"] == cb["position"] and ca["ring"] == cb["ring"]
    out = {}
    for name, field in ca["fields"].items():
        if field == cb["fields"][name]:
            out[name] = {"bit_changes": 0}
            if name == "logits":
                out[name]["top1_same"] = True
            continue
        scores = name == "logits"
        f, u = ("<f4", "<u4") if scores else ("<f2", "<u2")
        x = np.fromfile(a / name, dtype=f)
        y = np.fromfile(b / name, dtype=f)
        bits = x.view(u) != y.view(u)
        delta = np.abs(x.astype(np.float64) - y)
        record = {
            "bit_changes": int(bits.sum()),
            "changed_values": int((x != y).sum()),
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
        }
        if scores:
            record.update(
                top1_same=bool(x.argmax() == y.argmax()),
                top10_overlap=len(set(np.argsort(x)[-10:]) & set(np.argsort(y)[-10:])),
            )
        else:
            changed = bits.reshape(ca["rows"], -1).any(axis=1)
            start = ca["position"] - ca["rows"]
            record.update(
                rows_changed=int(changed.sum()),
                first_row=start + int(np.flatnonzero(changed)[0]),
                last_row=start + int(np.flatnonzero(changed)[-1]),
            )
        out[name] = record
    return out


def same(result):
    return all(x["bit_changes"] == 0 for x in result.values())


def case(tap, n):
    large = json.loads(Path("large.json").read_text())
    assert (
        len(large) == 100088
        and ids_sha(large)
        == json.loads(Path(__file__).with_name("ref.json").read_text())["cold"]["prompt_sha256"]
    )
    stem = f"edit-{tap}-{n}"
    prefix = large[:n]
    # The long question is followed by two alternative first answer tokens.
    # The shorter checks use equal cuts of the same public input.
    old = prefix + [41192]
    new = prefix + [14755]
    noise = large[15000:21144]
    assert len(prefix) == n and old[:-1] == new[:-1] and old[-1] != new[-1]
    result = {"tap": tap, "prefix": n, "runs": {}, "snapshots": {}, "diff": {}}
    dirs = {}

    def request(ask, key, ids, limit, cache=False, ckpt=False, split=0):
        d, seq, stat = ask(key, ids, limit, "state", cache=cache, ckpt=ckpt, split=split)
        dirs[key] = d
        data = {k: v for k, v in stat.items() if not k.endswith("_ms")}
        data["split"] = split
        result["runs"][key] = data
        result["snapshots"][key] = read_snapshot(d / "ready")
        assert result["snapshots"][key]["position"] == len(ids)
        if key == "edit":
            result["snapshots"]["restored"] = read_snapshot(d / "restored")
        return seq

    answer_cap = 96 if n == 100088 else 16
    with process(stem + "-restore", tap) as (_worker, ask):
        # At 100K also check the public retrieval answer before editing it.
        baseline = request(ask, "base", prefix, 96 if n == 100088 else 0, True, True)
        if n == 100088:
            result["base_output_matches_release"] = (
                ids_sha(baseline)
                == json.loads(Path(__file__).with_name("ref.json").read_text())["cold"]["sha256"]
            )
        request(ask, "original", old, 0, True)
        request(ask, "away", noise, 0, True)
        warm = request(ask, "edit", new, answer_cap, True)
    if n == 100088:
        result["edit_matches_reference_continuation"] = (
            ids_sha([14755] + warm)
            == json.loads(Path(__file__).with_name("ref.json").read_text())["cold"]["sha256"]
        )
    result["ring"] = result["snapshots"]["base"]["ring"]
    assert len(noise) == result["ring"]
    assert [r["reused"] for r in result["runs"].values()] == [0, n, 0, n]
    assert result["runs"]["edit"]["fresh"] == 1
    assert (dirs["edit"] / "restored").exists()
    lines = (dirs["edit"].parent / "stderr").read_text().splitlines()
    result["cache"] = [s for s in lines if s.startswith("muse: cache entries=")]
    assert len(result["cache"]) == 4 and all(
        "entries=1 " in s and s.endswith("evictions=0") for s in result["cache"]
    )
    restored = compare(dirs["base"] / "ready", dirs["edit"] / "restored")
    result["diff"]["restore"] = restored
    print(stem, "restore exact", same(restored), flush=True)
    for k in ("25.k", "25.v", "41.k", "41.v"):
        assert result["snapshots"]["base"]["fields"][k] != result["snapshots"]["away"]["fields"][k]
    previous = compare(dirs["original"] / "ready", dirs["edit"] / "ready")
    result["diff"]["old_vs_edit"] = previous
    print(
        stem,
        "positive control rows",
        [(k, v.get("rows_changed", 0)) for k, v in previous.items() if k != "logits"],
        flush=True,
    )
    for key, split in [("cold", 0), ("matched", n)]:
        if split and n % 2048 == 0:
            break
        with process(stem + "-" + key, tap) as (_p, ask):
            cold = request(ask, key, new, answer_cap, split=split)
        assert not result["runs"][key]["reused"]
        result["diff"][key] = compare(dirs["edit"] / "ready", dirs[key] / "ready")
        print(stem, key, "exact", same(result["diff"][key]), "IDs equal", cold == warm, flush=True)
        if same(result["diff"][key]) and cold == warm:
            break
    write(root / (stem + ".json"), result)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        tap, n = map(int, arg.split(":"))
        case(tap, n)
