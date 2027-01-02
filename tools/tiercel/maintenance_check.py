#!/usr/bin/env python3
"""Exercise the Strix Halo server without loading weights. See docs/STRIX_MAINTENANCE.md."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import itertools
import json
from pathlib import Path
import re
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "terminal"
QWEN = "d71f9a5952a5189046d24ea5f4d9a9212bd3afaa38c2c4d2a670e1020f18702d"
FLASH = "6f0a25857de7fddeff3e8acf1cb9e3cc46305cdb96b4396fd3da04c110dd4c54"
FLASH_DECODE_REVISION = "2027.1.2"
FLASH_DECODE_MODEL = "qwen3.8-flash-next-t2"
FLASH_DECODE_SOURCE = "0e4e172a721a56ac6cf45c551e401d8014355257"
FLASH_DECODE_BINARY = "ba757b2ea0bf0e76ffc042cccc8878ce2a73b8d69dad0e0adc9d3f2776372670"
FLASH_DECODE_TABLE = "6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22"
FLASH_DECODE_LICENSE = "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08"
FLASH_SOURCE = "d643f3e485723edc14c16d8d53af200aedc077af"
GLIMMER = "3f6789f7f641da516bd29ceb923b461996c5282ba0f403aa087c6a30a68d1c01"
NATIVE = "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791"
ORDER_SOURCE = "865b40578e2ef070308b92182b75a6d061690e28"
ORDER_BINARY = "d5e10b15eff38c6ff08f379e5333a7f301a32d53070c76b5bf9e31b9358d1ac4"
SUSTAIN_SOURCE = "b5726838c66b1706b148e7fdbe2348ec7f27c0c0"
SUSTAIN_BINARY = "d2f56a39518d026e82213b270108e2a6c849e5ac2d2c0d43a6fec333dc9764eb"
SUSTAIN_TABLE = "2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a"
SUSTAIN_VOCAB = "babbc134538fd9a85f9ee812cdcf51c910ea324d7acf94a94cc1afee981617d9"
DECODE_SOURCE = "3f242502a4162d3dc62cda2cbab8d51aa55304c3"
DECODE_BINARY = "9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac"
WIDE_SOURCE = "5e4005bb91e3364f56bad1de4648ff3a251799d9"
WIDE_BINARY = "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"
FAST_SOURCE = "f3d071772abba3b58db36adff8a9ef66e6768d8a"
FAST_BINARY = "4b473d30278a6ac3eaf65b43e09cbb3a14c64bd48883d46e3ec1288b655e91e0"
Q_SOURCE = "027fa4393a3d00d089a2e84ecd2ea1702274fc77"
G_SOURCE = "8be7a73e85d556ea2e3582a8a8f5421fbbf48f2a"
G52_SOURCE = "3dd34d9d1d9389c81460211bc4edb6700811d42b"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def qwen_manifest(root, name, source):
    """Reuse the original R2 profile. Only Flash-Next needs a different engine."""
    check(name in ("qwen4-q8-bf16", "flash-next-t2"), "unknown Qwen build")
    ref = root / "tools/tiercel/release" / (name + ".json")
    b = json.loads(ref.read_text(encoding="utf-8"))
    check(b["build"] == name and b["target"] == "gfx1151" and b["engine_source"] == Q_SOURCE,
          "unexpected R2 source profile")
    if name == "flash-next-t2":
        check(b["geometry"] == "flash_next" and b["launch"]["drafting"] == "dflash2"
              and b["launch"]["env"]["STRATA_LOOP_VHEAD_ORDER"] == "tiled",
              "unexpected two-pass Flash-Next profile")
        b.update(engine_source=FLASH_SOURCE, binary_sha256=FLASH)
    else:
        check(b["geometry"] == "q4_lite" and b["binary_sha256"] == QWEN, "unexpected Qwen4 profile")
    return dict(b, revision="r2.2", control_source=source)


def order_manifest(root, source):
    b = qwen_manifest(root, "qwen4-q8-bf16", source)
    b["launch"]["env"]["STRATA_HALO_Q4_ORDERED"] = "padded"
    return dict(b, revision="2026.12.3", engine_source=ORDER_SOURCE, binary_sha256=ORDER_BINARY)


def prefill_manifest(root, source):
    b = order_manifest(root, source)
    b["launch"]["env"].update(STRATA_HALO_Q4_EXPERT_WMMA="1", STRATA_HALO_Q4_GATES="1",
                              STRATA_HALO_Q4_SIDE_Z="1", STRATA_HALO_Q4_SIDE_SHARED="1")
    return dict(b, revision="2026.12.4", engine_source=FAST_SOURCE, binary_sha256=FAST_BINARY)


def wide_manifest(root, source):
    """Goldcrest on one 128 GiB Strix Halo. Keep the 2026.12.4 controls as an explicit fallback."""
    b = prefill_manifest(root, source)
    launch = b["launch"]
    args = launch["args"]
    for key, value in (("--prefill", "32768"), ("--expert-cache", "10240"), ("--ple-io", "ram")):
        args[args.index(key) + 1] = value
    launch["env"].update(STRATA_HALO_Q4_WIDE="1", STRATA_HALO_Q4_RESIDENT="1", STRATA_EVICT_VRAM_PAGE_CACHE="1",
                         STRATA_PLE_COMPACT="1", STRATA_PLE_COPY_STREAM="1",
                         ROC_ACTIVE_WAIT_TIMEOUT="0", ROC_CPU_WAIT_FOR_SIGNAL="1")
    return dict(b, revision="2026.12.5", engine_source=WIDE_SOURCE, binary_sha256=WIDE_BINARY)


def dflash2_profile():
    """The launcher enables this profile only for an explicitly supplied Q4_0 pack."""
    return {
        "pack_sha256": "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b",
        "vocab_sha256": "10ced158ff7a74a9fd76148ed2a3f44b7a83cec93d32a78c1e945b507f858452",
        "env": {
            "GOLDCREST_Q4_DFLASH2": "1",
            "GOLDCREST_Q4_DECODE": "1",
            "GOLDCREST_EXPERT_DOWN": "1",
            "GOLDCREST_ROWS": "1",
            "STRATA_SH_STREAM": "1",
            "STRATA_VERIFY_EARLY_PLE_FLAG": "1",
            "STRATA_FUSE_HITS": "1",
            "STRATA_FUSE_WAIT": "1",
            "STRATA_SIDE_MIXER": "2",
            "STRATA_VERIFY_QDEDUP": "1",
            "STRATA_KQP_AMD_BATCH": "0",
            "STRATA_KQP_AMD_DEC": "1",
            "STRATA_KQP_AMD_WMMA_DENSE": "0",
            "STRATA_KQP_STRIX": "1",
            "STRATA_KQP_STRIX_EXACT": "1",
            "STRATA_UBTREE": "1",
        },
    }


def decode_manifest(root, source):
    """Retain the MTP launch and keep the speculative settings separate."""
    return dict(wide_manifest(root, source), revision="2026.12.6", engine_source=DECODE_SOURCE,
                binary_sha256=DECODE_BINARY, dflash2=dflash2_profile())


def sustain_manifest(root, source):
    """The small projection table is used only to propose draft tokens."""
    profile = dflash2_profile()
    profile.update(vocab_sha256=SUSTAIN_VOCAB,
                   projection_sha256=SUSTAIN_TABLE, projection_bytes=14902912,
                   projection="data/qwen4-draft-r256.bin")
    profile["env"].update(GOLDCREST_Q4_SUSTAIN="1", DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING="2")
    return dict(wide_manifest(root, source), revision="2027.1.1", engine_source=SUSTAIN_SOURCE,
                binary_sha256=SUSTAIN_BINARY, dflash2=profile)


def flash_decode_manifest(root, source):
    """Keep the original launch as the default. The projection is an opt-in."""
    base = qwen_manifest(root, "flash-next-t2", source)
    table = dict(projection="data/flash-next-draft-r256.bin", projection_bytes=36454400,
                 projection_sha256=FLASH_DECODE_TABLE, license_sha256=FLASH_DECODE_LICENSE,
                 pack_sha256="4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c")
    tag = "v" + FLASH_DECODE_REVISION
    return dict(base, revision=FLASH_DECODE_REVISION, build=FLASH_DECODE_MODEL,
                release_name=f"Goldcrest {tag} · Qwen3.8 Flash-Next",
                archive=f"goldcrest-{tag}-gfx1151-{FLASH_DECODE_MODEL}",
                engine_source=FLASH_DECODE_SOURCE, binary_sha256=FLASH_DECODE_BINARY, flash_decode=table)


def package(root, expected_source=None):
    """Check release identities. Check the external archive checksum before extracting it."""
    b = json.loads((root / "BUILD.json").read_text(encoding="utf-8"))
    revision, source = b["revision"], b["control_source"]
    check(re.fullmatch(r"[a-f0-9]{40}", source), "invalid Control revision")
    if expected_source is not None:
        check(source == expected_source, "unexpected Control revision")
    if revision == FLASH_DECODE_REVISION:
        check(b == flash_decode_manifest(root, source), "changed Goldcrest Flash-Next profile")
        data = root / b["flash_decode"]["projection"]
        check(data.is_file() and data.stat().st_size == 36454400 and digest(data) == FLASH_DECODE_TABLE,
              "missing or changed Flash-Next projection")
        check(digest(root / "data/LICENSE-Qwen.txt") == FLASH_DECODE_LICENSE and
              (root / "data/NOTICE.txt").is_file(), "missing or changed Flash-Next notices")
        workers = [("strata", "binary_sha256", FLASH_DECODE_BINARY)]
    elif revision == "2027.1.1":
        check(b == sustain_manifest(root, source), "changed Goldcrest Qwen4 sustained decode profile")
        data = root / b["dflash2"]["projection"]
        check(data.is_file() and data.stat().st_size == 14902912 and digest(data) == SUSTAIN_TABLE,
              "missing or changed draft projection")
        workers = [("strata", "binary_sha256", SUSTAIN_BINARY)]
    elif revision == "2026.12.6":
        check(b == decode_manifest(root, source), "changed Goldcrest Qwen4 decode profile")
        workers = [("strata", "binary_sha256", DECODE_BINARY)]
    elif revision == "2026.12.5":
        check(b == wide_manifest(root, source), "changed Goldcrest Qwen4 profile")
        workers = [("strata", "binary_sha256", WIDE_BINARY)]
    elif revision == "2026.12.4":
        check(b == prefill_manifest(root, source), "changed Qwen4 prefill profile")
        workers = [("strata", "binary_sha256", FAST_BINARY)]
    elif revision == "2026.12.3":
        check(b == order_manifest(root, source), "changed Qwen4 replay profile")
        workers = [("strata", "binary_sha256", ORDER_BINARY)]
    elif revision == "r2.2":
        reference = qwen_manifest(root, b["build"], source)
        check(b == reference, "changed R2.2 profile")
        workers = [("strata", "binary_sha256", reference["binary_sha256"])]
    elif revision == "r2.1":
        check(b["build"] == "qwen4-q8-bf16" and b["geometry"] == "q4_lite"
              and b["target"] == "gfx1151" and b["engine_source"] == Q_SOURCE, "wrong Qwen4 build")
        workers = [("strata", "binary_sha256", QWEN)]
        reference = json.loads((root / "tools/tiercel/release/qwen4-q8-bf16.json").read_text(encoding="utf-8"))
        check(b == dict(reference, revision=revision, control_source=source), "changed Qwen4 R2 profile")
    elif revision in ("r5.2", "r5.3"):
        check(b["arch"] == "muse_glimmer" and b["gpu"] == "gfx1151" and b["source"] == source
              and b["engine_source"] == G52_SOURCE and b["prefill"] == "gfx1151-r5-native"
              and b["native_worker"] == "bin/strata-muse-glimmer" and b["default_precision"] == "native"
              and b["stage_global_kv"] is True and b["packed_split"] is False
              and b["prompt_lookup_default"] is False and "mixed_worker" not in b,
              "wrong native Glimmer build")
        check(set((root / "bin").glob("strata-muse-glimmer*")) == {root / b["native_worker"]},
              "This archive requires exactly one native worker")
        workers = [("strata-muse-glimmer", "binary_sha256", NATIVE)]
    elif revision == "r5.1":
        check(b["arch"] == "muse_glimmer" and b["gpu"] == "gfx1151" and b["source"] == source
              and b["engine_source"] == G_SOURCE and b["prefill"] == "gfx1151-r5-mixed"
              and b["default_precision"] == "mixed" and b["prompt_lookup_default"] is False,
              "wrong Glimmer R5 build")
        workers = [("strata-muse-glimmer", "binary_sha256", GLIMMER),
                   ("strata-muse-glimmer-native", "native_binary_sha256", NATIVE)]
    else:
        raise ValueError("unknown Strix Halo maintenance revision")
    for exe, field, sha in workers:
        check(b[field] == sha == digest(root / "bin" / exe), f"unexpected worker {exe}")
    check((root / "terminal/serve/fifo_lock.py").is_file(), "missing queue implementation")
    return {"revision": revision, "control": source, "workers": len(workers)}


XML = (
    '<service>\n  <parameter name="a">1</parameter>\n  <parameter name="b">2</parameter>\n</service>',
    '<configuration>\n  <parameter name="a">1</parameter>\n</configuration>',
    '<c><parameter>x</parameter></c>',
    '<example>\n<parameter=k>\nv\n</parameter>\n</example>',
    '<parameter name="a">1</parameter>',
    '<r>\n<parameter name="x"/>\n<parameter name="y">text</parameter>\n</r>',
    '<root><parameter name="a"><parameter name="b">1</parameter></parameter></root>',
    '<r>\n  <parameter name="α">δ</parameter>\n  <parameter name="β">ú</parameter>\n</r>',
)


def xml_cases():
    from serve.frontend import OutputParser

    props = {key: {"type": "string"} for key in ("path", "content")}
    tools = [{"name": "write", "parameters": {"type": "object", "properties": props}}]
    cases = streamed = 0
    flags = (False, True)
    for xml, reverse, recover, stream, chunk in itertools.product(XML, flags, flags, flags, (1, 7, 0)):
        args = [("content", xml), ("path", "s.xml")]
        if reverse:
            args.reverse()
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args)
        text = f"<tool_call>\n<function=write>\n{body}</function>\n</tool_call>"
        p = OutputParser(thinking=False, tools=tools, stream_tools=stream, recover=recover, declared_only=True)
        step = chunk or len(text)
        events = []
        for i in range(0, len(text), step):
            events.extend(p.feed(text[i:i + step]))
        events.extend(p.finish("stop"))
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        check(calls == [("write", dict(args))], f"XML case {cases} changed the file")
        if stream:
            data = "".join(e.text for e in events if e.kind == "tool_args")
            check(json.loads(data) == dict(args), f"XML stream {streamed} differs")
            streamed += 1
        cases += 1
    return {"completed": cases, "streamed_subset": streamed}


def glimmer_cases():
    from serve.muse_glimmer import OutputParser

    alternatives = [{"type": "string"}, {"type": "null"}]
    schemas = ({"type": "string"}, {"type": ["string", "null"]},
               {"oneOf": alternatives}, {"anyOf": alternatives})
    inputs = ("true", "false", "123", '{"team":"red"}', "[1,2]", "Brandys", "null")
    numeric = [("NaN", "number", "NaN"), ("1e999", "number", "1e999"),
               ("-Infinity", "number", "-Infinity"), ("[1,NaN,2]", "array", [1, "NaN", 2]),
               ('{"x":1e999,"z":12345678901234567895}', "object", {"x": "1e999", "z": 12345678901234567895}),
               ('{"y":[Infinity,0.5]}', "object", {"y": ["Infinity", 0.5]}),
               ("9007199254740993", "number", 9007199254740993)]
    cases = [(raw, schema, None if schema != schemas[0] and raw == "null" else raw)
             for raw, schema in itertools.product(inputs, schemas)]
    cases.extend((raw, {"type": kind}, expected) for raw, kind, expected in numeric)
    for raw, schema, expected in cases:
        tool = {"name": "write_note", "parameters": {"type": "object", "required": ["payload"],
                "properties": {"payload": schema}}}
        body = ('<atem:function_calls>\n<atem:invoke name="write_note">\n<atem:parameter name="payload">'
                + raw + '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        parts = [(" to=write_note", False), ("<|message|>", True), (body, False), ("<|eom|>", True)]
        for chunk, tokens in itertools.product((1, 3, 7, 4096), (False, True)):
            parser = OutputParser(tools=[tool], declared_only=True)
            events = []
            for part, special in (parts if tokens else [("".join(p for p, _ in parts), False)]):
                step = len(part) if special else chunk
                for pos in range(0, len(part), step):
                    piece = part[pos:pos + step]
                    events.extend(parser.feed_token(piece, is_special=special) if tokens else parser.feed(piece))
            events.extend(parser.finish("stop"))
            calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
            check(calls == [("write_note", {"payload": expected})]
                  and type(calls[0][1]["payload"]) is type(expected), f"changed {raw} for {schema}")
            json.dumps(calls, allow_nan=False)
    return {"text_cases": len(inputs) * len(schemas), "numeric_cases": len(numeric), "feeds_per_case": 8}


def service_checks(queue):
    from serve.frontend import ChatTemplate
    from serve.server import ByteTokenizer, MockEngine, QUEUE_BEAT_S, Service, serve

    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(CONTROL / "serve/chat_template.jinja"))
    httpd = serve(svc, host="127.0.0.1", port=0)
    streams = []
    try:
        for route, end in (("chat/completions", b"data: [DONE]\n\n"), ("messages", b"event: message_stop"),
                           ("responses", b"event: response.completed")):
            body = {"model": svc.model, "stream": True}
            if route == "responses":
                body.update(input="hi", max_output_tokens=32)
            else:
                body.update(messages=[{"role": "user", "content": "hi"}], max_tokens=32)
            conn = http.client.HTTPConnection(*httpd.server_address, timeout=15)
            try:
                conn.request("POST", "/v1/" + route, json.dumps(body), {"Content-Type": "application/json"})
                r = conn.getresponse()
                check(r.status == 200 and r.version == 11 and r.chunked, f"bad HTTP framing for {route}")
                check(r.getheader("Content-Type") == "text/event-stream; charset=utf-8", "missing UTF-8 header")
                check(end in r.read(), f"missing final event for {route}")
                streams.append(route)
            finally:
                conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    result = {"streams": streams}
    if not queue:
        return result

    # Six arrivals span the first keepalive of request 1. No GPU or existing server is used.
    check(QUEUE_BEAT_S == 10.0, "this replay assumes a ten-second queue interval")
    served, errors, pings = [], [], []

    class Engine(MockEngine):
        def generate(self, ids, *args, **kwargs):
            served.append(tok.decode(ids))
            yield from super().generate(ids, *args, **kwargs)

    svc = Service(Engine(tok, "ok"), tok, ChatTemplate(CONTROL / "serve/chat_template.jinja"))

    def run(name):
        try:
            for event, _ in svc.run(tok.encode(name), False, None, 8, {}, threading.Event()):
                if event == "ping":
                    pings.append(name)
        except Exception as exc:
            errors.append(str(exc))

    threads = []
    with svc.fifo:
        start = time.monotonic()
        for i, at in enumerate((0, 1.8, 4, 6, 9, 10.15), 1):
            time.sleep(max(0, start + at - time.monotonic()))
            threads.append(threading.Thread(target=run, args=(str(i),), daemon=True))
            threads[-1].start()
        time.sleep(0.65)
    for thread in threads:
        thread.join(10)
    check(not errors and "1" in pings and served == list("123456"), (errors, pings, served))
    result.update(queue_order=served, keepalives=pings)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="check the unpacked maintenance binaries and metadata")
    parser.add_argument("--expected-source", help="full commit ID of the release tag")
    parser.add_argument("--identity-only", action="store_true", help="skip server tests, standard library only")
    parser.add_argument("--queue", action="store_true", help="also replay six staggered requests over eleven seconds")
    args = parser.parse_args()
    if args.identity_only and args.queue:
        parser.error("--queue needs the server checks")
    if (args.identity_only or args.expected_source) and not args.package:
        parser.error("use --package for archive checks")
    result = {}
    if args.package:
        result.update(package(ROOT, args.expected_source))
    if not args.identity_only:
        sys.path.insert(0, str(CONTROL))
        if result.get("revision") not in ("r5.1", "r5.2", "r5.3"):
            result["qwen4"] = xml_cases()
        if result.get("revision") not in ("r2.1", "r2.2", "2026.12.3", "2026.12.4", "2026.12.5", "2026.12.6", "2027.1.1",
                                           FLASH_DECODE_REVISION):
            result["glimmer"] = glimmer_cases()
        # Server logs go to the terminal, leaving one JSON document on stdout.
        with contextlib.redirect_stdout(sys.stderr):
            result["server"] = service_checks(args.queue)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
