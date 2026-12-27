"""Test the whole attention control on the original long restore and one fresh token."""

import json
from contextlib import chdir
from pathlib import Path

from bench import checksum, ids_sha
from measure import process, root, scratch, write
from state import compare, read_snapshot, same


def check():
    n = 100088
    ref = json.loads((root / "edit-41-100088.json").read_text())
    large = json.loads(Path("large.json").read_text())
    assert len(large) == n and ids_sha(large) == ref["runs"]["base"]["prompt_sha256"]
    prompts = {
        "base": large,
        "original": large + [41192],
        "away": large[15000:21144],
        "edit": large + [14755],
    }
    result = {"binary": checksum("whole/probe"), "runs": {}, "snapshots": {}, "diff": {}}
    with chdir("whole"), process("whole-long", 41) as (_p, ask):
        for label, seq in prompts.items():
            d, tokens, row = ask(
                label, seq, 0, "state", cache=True, ckpt=label == "base", draft=False
            )
            check_keys = ("inputs", "prompt_sha256", "fresh", "reused")
            assert not tokens and row["finish"] == "prefill"
            assert all(row[k] == ref["runs"][label][k] for k in check_keys)
            result["runs"][label] = {k: row[k] for k in check_keys}
            result["snapshots"][label] = read_snapshot(d / "ready")
    home = scratch / "whole-long"
    restored = home / "edit/restored"
    result["snapshots"]["restored"] = read_snapshot(restored)
    base = scratch / "edit-41-100088-restore"
    for label, a, b in [
        ("prefix", home / "base/ready", base / "base/ready"),
        ("restore", home / "base/ready", restored),
        ("cold", home / "edit/ready", scratch / "edit-41-100088-cold/cold/ready"),
        ("usual", home / "edit/ready", base / "edit/ready"),
        ("old_vs_edit", home / "original/ready", home / "edit/ready"),
    ]:
        diff = compare(a, b)
        result["diff"][label] = diff
        print("whole control", label, same(diff), diff["logits"]["bit_changes"], flush=True)
    write(root / "whole-long.json", result)


if __name__ == "__main__":
    check()
