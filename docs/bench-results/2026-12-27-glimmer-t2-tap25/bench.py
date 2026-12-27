"""Small pipe client for the opt-in v2026.12.1 Glimmer loop worker. Python 3.10+."""

import hashlib
import json
import os
import struct
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

here = Path(__file__).resolve().parent
models = Path(os.environ["MODELS"])
adapter = Path(os.environ["ADAPTER"])
tasks = json.loads((here / "tasks.json").read_text())


def ids_sha(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def checksum(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def vitals():
    m = {
        f.split(":")[0]: int(f.split()[1]) // 1024
        for f in Path("/proc/meminfo").read_text().splitlines()
        if f.split(":")[0] in ("MemAvailable", "SwapFree")
    }
    for f in Path("/sys/class/hwmon/").glob("*/name"):
        name = f.read_text().strip()
        if name in ("amdgpu", "k10temp") and f.with_name("temp1_input").exists():
            m[name + "_mC"] = int(f.with_name("temp1_input").read_text())
    return m


@contextmanager
def worker(exe, log, env=None, *, loop=True):
    if vitals()["MemAvailable"] < 48000:
        raise RuntimeError("Low available memory")
    with Path(log).open("x") as stderr:
        p = subprocess.Popen(
            [
                str(Path(exe).resolve()),
                "--serve",
                "--model",
                str(models / "INT4"),
                "--ctx",
                "131072",
                "--chunk",
                "2048",
                "--conversation-cache-mib",
                "4096",
                "--conversation-cache-slots",
                "4",
                "--min-free-mib",
                "32768",
                *(["--loop-adapter", str(adapter)] if loop else []),
                "--dflash-model",
                str(models / "INT4-assistant"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            env={**os.environ, "STRATA_CONV_CACHE_GDSF": "1", **(env or {})},
            text=True,
            bufsize=1,
        )
        try:
            info = p.stdout.readline().strip()
            assert "drafter=dflash2" in info and "prompt_lookup=0" in info, info
            if loop:
                assert (
                    "passes=2 visits=68" in info and "loop_sha256=" + checksum(adapter) in info
                ), info
            else:
                assert "loop_sha256=" not in info and "passes=2" not in info, info
                if Path(exe).name == "probe":
                    assert "passes=1 visits=52" in info, info
            assert p.stdout.readline().startswith("READY 131072")
            yield p, info
        finally:
            if p.poll() is None:
                try:
                    send(p, "QUIT")
                    p.wait(timeout=45)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    p.kill()
                    p.wait()
            assert p.returncode == 0, (p.returncode, log)


def send(p, s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def clear(p):
    send(p, "CLEAR")
    assert p.stdout.readline().strip() == "CLEARED"


def run(p, name, ids, limit, draft=True, cache=False, ckpt=None):
    args = f"temperature=0 cache_prompt={int(cache)} ckpt={int(cache if ckpt is None else ckpt)} dflash2={int(draft)} prefill={int(limit == 0)}"
    cmd = f"GEN {limit} {args} " + ",".join(map(str, ids))
    tokens = []
    began = time.monotonic()
    send(p, cmd)
    while True:
        t = p.stdout.readline().split()
        if not t or t[0] == "ERR":
            raise RuntimeError(t)
        if t[0] == "T":
            tokens.append(int(t[1]))
        elif t[0] == "DONE":
            break
        else:
            assert t[0] in ("PP", "RESUME"), t
    assert (len(tokens), len(ids)) == (int(t[1]), int(t[2])) and int(t[14]) + int(t[8]) == len(ids)
    return tokens, {
        "name": name,
        "inputs": len(ids),
        "prompt_sha256": ids_sha(ids),
        "tokens": len(tokens),
        "sha256": ids_sha(tokens),
        "prefill_ms": float(t[3]),
        "decode_ms": float(t[4]),
        "finish": t[5],
        "accepted": int(t[6]),
        "offered": int(t[7]),
        "reused": int(t[8]),
        "fresh": int(t[14]),
        "wall_ms": round((time.monotonic() - began) * 1000, 3),
    }


def compare():
    out = Path("timing")
    out.mkdir(exist_ok=True)
    for rep, tap in enumerate(("last", "first", "first", "last")):
        exe = Path("lean") / tap
        name = f"{rep}-{tap}"
        result = {"arm": tap, "rep": rep, "binary": checksum(exe), "start": vitals(), "runs": []}
        with worker(exe, out / (name + ".log")) as (p, info):
            result["info"] = info
            run(p, "warm", tasks["warm"], 4)
            clear(p)
            for x in tasks["tasks"]:
                _ids, m = run(p, x["name"], x["ids"], x["limit"])
                assert m["reused"] == 0
                result["runs"].append(m)
                print(
                    name,
                    x["name"],
                    m["tokens"],
                    m["accepted"],
                    m["offered"],
                    m["sha256"][:12],
                    m["decode_ms"],
                    flush=True,
                )
            result["end"] = vitals()
        (out / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    compare()
