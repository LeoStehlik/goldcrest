#!/usr/bin/env python3
"""Emit the isolated Qwen worker requests, one per line. This does not start a worker."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FINGERPRINT = "0995e1adc507c0b47c9a17834ce78780336b3629235bdfff3a2c0a3715f6b57b"


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def inputs(mode, pin):
    words = json.loads((HERE / "records/qwen-input.json").read_bytes())["prompt"]
    if len(words) != 4097 or digest(words) != FINGERPRINT:
        raise ValueError("other fixture")
    if mode == "split":
        # The final ID is read after the last batched or short segment.
        yield f"GEN 48 temperature=0 seed=111 pin={pin} prefill=0 ckpt=1 " + ",".join(
            map(str, words)
        )
    else:
        captures = json.loads((HERE / "records/qwen.json").read_bytes())
        for row in captures[mode]["records"]:
            prompt = words[: row["inputs"]]
            if digest(prompt) != row["in_sha"]:
                raise ValueError("other prefix")
            n = row["limit"]
            prefix = int(n == 0)
            yield (
                f"GEN {n} temperature=0 seed=111 prefill={prefix} ckpt={prefix} "
                + ",".join(map(str, prompt))
            )
    yield "QUIT"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "arm", choices=("q4v4", "q4target2", "q4limitdef", "q4limit0", "flash2", "split")
    )
    cli.add_argument("--pin", type=int, choices=(0, 4080, 4081))
    args = cli.parse_args()
    if (args.arm == "split") != (args.pin is not None):
        cli.error("--pin is required for split and only applies there")
    for line in inputs(args.arm, args.pin):
        print(line)
