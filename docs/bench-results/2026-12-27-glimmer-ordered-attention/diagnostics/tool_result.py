"""Local-only launch and a real tool round-trip, followed by changed tool output."""

import argparse
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib import error


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@contextmanager
def serve(pack, mode, log, *, worker_default):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        sys.executable,
        "-Bu",
        str(pack / "tools/tiercel/glimmer.py"),
        "--port",
        str(port),
        "--model",
        os.environ["MODELS"] + "/INT4",
        "--draft",
        os.environ["MODELS"] + "/INT4-assistant",
        "--context",
        "8192",
        "--cache-mib",
        "2048",
        "--cache-slots",
        "2",
        "--effort",
        "xhigh",
    ]
    if not worker_default:
        command.extend(["--attention-order", "whole"])
    if mode == "t2":
        command.extend(
            [
                "--exe",
                str(pack / "bin/strata-muse-glimmer-loop"),
                "--loop-adapter",
                os.environ["ADAPTER"],
            ]
        )
    plan = json.loads(subprocess.check_output(command + ["--plan"]))
    if worker_default:
        assert "--attention-order" not in plan["args"]
    else:
        assert plan["args"][plan["args"].index("--attention-order") + 1] == "whole"
    details = subprocess.check_output(
        [plan["exe"], "--inspect", *plan["args"]], text=True
    )
    assert "attention_order=whole" in details.split()
    assert plan["muse_reasoning_effort"] == "xhigh"
    api.MODEL_ID = plan["model_name"]
    key = secrets.token_urlsafe(32)
    client = api.Client(port, key)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(
        STRATA_API_KEY=key,
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    with log.open("x") as out:
        p = subprocess.Popen(
            command, stdout=out, stderr=out, env=env, cwd=pack, start_new_session=True
        )
        try:
            for _ in range(120):
                if p.poll() is not None:
                    raise RuntimeError(("server stopped", p.returncode))
                try:
                    client.verify_endpoint()
                    break
                except (error.URLError, ConnectionError, TimeoutError):
                    time.sleep(1)
            else:
                raise TimeoutError("server not ready")
            yield (
                client,
                {
                    "model": plan["model_name"],
                    "order": "whole",
                    "worker_default": worker_default,
                    "effort": "xhigh",
                    "worker": sha_file(plan["exe"]),
                },
            )
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            try:
                os.killpg(p.pid, 0)
            except ProcessLookupError:
                pass
            else:
                os.killpg(p.pid, signal.SIGTERM)
                raise RuntimeError("server did not stop its worker")


def scenario(c, info, output):
    tool = {
        "type": "function",
        "function": {
            "name": "lookup_print",
            "description": "Look up a print by its plate.",
            "parameters": {
                "type": "object",
                "properties": {"plate": {"type": "integer"}},
                "required": ["plate"],
                "additionalProperties": False,
            },
        },
    }
    # Long enough to park. No real conversations or tools are used.
    first = [
        {
            "role": "system",
            "content": "You are the print cataloguer. These are unrelated paper stock notes. Ignore them when retrieving a print.\n"
            + "\n".join(
                f"Stock {n}: {n % 7 + 1} cartons stored on shelf {n % 5 + 1}."
                for n in range(95)
            ),
        }
    ]
    first += api.user(
        "Call lookup_print with plate 17. When the result comes back, reply with only its catalogue code."
    )

    def post(name, prompt, **opt):
        text, calls, row = c.send(name, prompt, tools=[tool], max_tokens=512, **opt)
        row["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        output.write_text(json.dumps(info | {"calls": c.rows}, indent=2) + "\n")
        return text, calls, row

    def lookup(label):
        _, calls, row = post(
            label,
            first,
            tool_choice={"type": "function", "function": {"name": "lookup_print"}},
        )
        assert row["finish"] == "tool_calls" and len(calls) == 1
        method = calls[0]["function"]
        assert method["name"] == "lookup_print" and json.loads(method["arguments"]) == {
            "plate": 17
        }
        return first + [{"role": "assistant", "content": None, "tool_calls": calls}]

    def returned(history, label, code, **opts):
        invocation = history[-1]["tool_calls"][0]
        messages = history + [
            {
                "role": "tool",
                "tool_call_id": invocation["id"],
                "content": json.dumps({"catalogue_code": code}),
            }
        ]
        text, cs, r = post(label, messages, **opts)
        assert text == code and not cs and r["finish"] == "stop", (label, "output")
        return r

    def match(a, b):
        for key in ["text_sha256", "prompt_tokens", "generated_tokens", "finish"]:
            assert a[key] == b[key], (key, a["label"], b["label"])

    initial = lookup("lookup")
    hot = returned(initial, "live-result", "DART-4617")
    assert hot["cached_tokens"] == 2076 and hot["prompt_tokens"] == 2109
    edit = returned(initial, "corrected", "ROCK-8517")
    fresh = returned(
        initial,
        "fresh-result",
        "DART-4617",
        cache_prompt=False,
        strata_checkpoint=False,
    )
    fresh_edit = returned(
        initial,
        "fresh-correction",
        "ROCK-8517",
        cache_prompt=False,
        strata_checkpoint=False,
    )
    assert fresh["cached_tokens"] == fresh_edit["cached_tokens"] == 0
    assert edit["cached_tokens"] == 0, (
        "edit no longer takes the measured full-read path"
    )
    match(hot, fresh)
    match(edit, fresh_edit)
    again = lookup("lookup-again")
    second = returned(again, "second-live-result", "ROCK-8517")
    assert second["cached_tokens"] == 2076 and second["prompt_tokens"] == 2109
    match(second, fresh_edit)
    info["exact_visible_answers"] = True
    output.write_text(json.dumps(info | {"calls": c.rows}, indent=2) + "\n")
    print(info["model"], "passed.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path, help="unpacked candidate archive")
    parser.add_argument("out", type=Path, help="fresh private output directory")
    parser.add_argument(
        "--worker-default",
        action="store_true",
        help="require whole order without a launcher override",
    )
    args = parser.parse_args()
    pack = args.runtime.resolve()
    for name in ("MODELS", "ADAPTER"):
        assert Path(os.environ[name]).is_absolute(), name
    args.out.mkdir(mode=0o700, exist_ok=False)
    sys.path.insert(0, str(pack / "tools/tiercel"))
    import glimmer_http_check as api

    for m in ["stock", "t2"]:
        prefix = args.out / m
        with serve(
            pack, m, prefix.with_suffix(".log"), worker_default=args.worker_default
        ) as (c, info):
            scenario(c, info, prefix.with_suffix(".json"))
