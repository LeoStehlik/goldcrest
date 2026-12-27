#!/usr/bin/env python3
"""Compare a fresh verify.py run with the original ordered-attention traces.

The files under lab/private stay local. We compare hashes and numerical
metadata only. Checks do not depend on execution time or service state.
"""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path

REFERENCE = Path(__file__).with_name("glimmer_order_traces.json")
FIELDS = (
    "inputs",
    "prompt_sha256",
    "tokens",
    "sha256",
    "finish",
    "reused",
    "fresh",
    "accepted",
    "offered",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases(long):
    yield "source/origin"
    for lane in ("release", "trial", "singleton"):
        for label in ("forced", "hot", "committed", "cold"):
            yield lane + "/" + label
    for anchor in (1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 512):
        yield f"singleton/anchor-{anchor}"
    for family in ("stock", "t2"):
        for size in (258, 4097):
            for mode in ("draft", "target", "mutant"):
                yield f"{family}-{size}-{mode}/{mode}"
    if long:
        for label in ("base", "away", "edit", "generate", "follow", "reread", "cold"):
            yield "long/" + label


def measure(directory):
    start = json.loads((directory.parent / "start.json").read_bytes())
    stats = json.loads((directory / "record.json").read_bytes())
    output = json.loads((directory / "output.json").read_bytes())
    events = (directory / "events").read_bytes()
    require(stats["name"] == directory.name, "wrong request label")
    require(stats["tokens"] == len(output), "incorrect output count")
    require(stats["fresh"] + stats["reused"] == stats["inputs"], "incorrect input count")
    digest = sha256(struct.pack(f"<{len(output)}I", *output)).hexdigest()
    require(digest == stats["sha256"], "output does not match recorded digest")
    require(start["tap"] == 41, "different draft tap")
    return {
        **{key: stats[key] for key in FIELDS},
        "setup": sha256(start["info"].encode()).hexdigest(),
        "events": sha256(events).hexdigest(),
        "rows": sum(line.startswith(b"row-") for line in events.splitlines()),
    }


def compare(root, reference, long=False):
    require(set(reference) == set(cases(True)), "incomplete reference")
    controls = trials = rows = 0
    for label in cases(long):
        expected = reference[label]
        try:
            actual = measure(root / label)
        except (KeyError, OSError, TypeError, ValueError, struct.error) as error:
            raise ValueError(f"{label} missing or invalid ({type(error).__name__})") from error
        require(actual.keys() == expected.keys(), f"{label} incomplete comparison")
        for field, value in actual.items():
            require(expected[field] == value, f"{label} differs in {field}")
        if label.startswith(("source/", "release/")):
            controls += 1
        else:
            trials += 1
            rows += actual["rows"]
    return controls, trials, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path, help="directory made by diagnostics/prepare.sh")
    parser.add_argument("--long", action="store_true", help="also require all 100K records")
    args = parser.parse_args()
    pinned = REFERENCE.read_bytes()
    require(
        sha256(pinned).hexdigest()
        == "557afb9cefa8b72c9de516e7a3ad499492a7c86c621b98b6ec754e512b856fe5",
        "unexpected reference file",
    )
    reference = json.loads(pinned)
    controls, trials, rows = compare(args.proof / "lab/private", reference, args.long)
    print(
        f"Matched {controls} release controls, {trials} candidate requests and {rows} recorded candidate score rows."
    )


if __name__ == "__main__":
    main()
