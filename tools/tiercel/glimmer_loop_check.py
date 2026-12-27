#!/usr/bin/env python3
"""Check an unpacked Glimmer T2 preview and optional adapter without starting a service."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
VERSION = "2026.12.1"
TAG = "v" + VERSION
UPSTREAM = {"version": "v0.2.34", "commit": "eb6613fa60b2cf8ce565bd240950988ff67baf22"}
ADAPTER = "1e30a760d3b4937a623d75713c6cdb13f6b8e2b89d411e03d21c69abf12ea411"
TARGET = "muse-glimmer-1.5-30b-int4"
STOCK = "strata-muse-glimmer"
LOOP = STOCK + "-loop"
BASE = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
GUFO = "e88cc56961804482520df82a85ec7bebe83a6dea"
DIGESTS = {
    STOCK: "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791",
    LOOP: "8e56e600fb9538fca57d3cab511cad6174bb6e9418b0931d560684ddcb65235b",
}

# This candidate deliberately reuses the already published training export.
# Keep the original verifier pins intact for the archived experiments.
# The first study is immutable. Identify both worker families even when the
# new candidate has identical answers on the regression inputs.
FIRST_ORDER_VERSION = "2026.12.2-rc.1"
FIRST_ORDER_DIGESTS = {
    STOCK: "534bd11bb405294a6536ab239982de8912ea793ed4c15b18eb1cd89164c5a0c9",
    LOOP: "34dba660fe8b8037d4fac5b4db5676c0d0bfa908e4428cdb89d0d1ae47a16f2f",
}
ORDER_VERSION = "2026.12.2-rc.2"
ORDER_SOURCE = "ac03d096d8387d3eee6e0e89983128936fa26ca8"
ORDER_TREE = "e8e96cbf8422703a68786b93c82d14158de58892"  # engine/src/muse_glimmer
ADAPTER_SOURCE = "3d17bc21294ac3104c7c3025eb6c87f2c7accb95"
ORDER_DATA = Path("docs/bench-results/2026-12-27-glimmer-ordered-attention")
ORDER_DIGESTS = {
    STOCK: "ab1a7cc8a7588505d5d8693457eb7008febc1b59d550403ba19570c80379ceb2",
    LOOP: "1921458e1077fc8af36312627368fbd1b3f8d1e9cc4101d95bac3371ab112be9",
}
ORDER_BUILDS = {
    FIRST_ORDER_VERSION: ("27fc6ffe2666bcdbf0fe947b776d185b86ff8d6d",
                          "e5e333746f58b391aec5dac8a584f1e675ca2315",
                          FIRST_ORDER_DIGESTS),
    ORDER_VERSION: (ORDER_SOURCE, ORDER_TREE, ORDER_DIGESTS),
}
CONFIG = "4cb8f3900991cd47db0249686507a43a5354f36f6a9718c8e78cab103a69c0f6"
PARAMETERS = 32_077_312
TENSORS = 494


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_files(root):
    """Check all manifest paths. Permit the untracked files created by Python imports."""
    seen = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and rel.parts, "invalid manifest path")
        require(rel not in seen, "duplicate manifest path")
        path = root / rel
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(),
                "unexpected file location")
        require(sha(path) == checksum, f"content differs in {rel}")
        seen.add(rel)
    require(seen, "empty package manifest")
    return seen


def check_release(info, key, *, version=VERSION):
    require(info.get("version") == version and info.get("tag") == "v" + version
            and info.get("upstream_base") == UPSTREAM, "different preview release")
    revision = info.get(key)
    require(isinstance(revision, str) and len(revision) == 40
            and all(c in "0123456789abcdef" for c in revision), "invalid source revision")
    return revision


def check_workers(root, *, ordered=False):
    files = verify_files(root)
    require({Path("BUILD.json"), Path("tools/tiercel/glimmer.py"), Path("terminal/serve/server.py"),
             Path("docs/glimmer-t2/ledger.jsonl"), Path("tools/tiercel/glimmer_t2_report.py"),
             Path("tools/tiercel/glimmer_t2_answer.py"), Path("docs/glimmer-t2/serving.json"),
             Path("docs/glimmer-t2/serving-audit.py"), Path("tools/tiercel/glimmer_termination.py"),
             Path("docs/glimmer-t2/termination.jsonl"), Path("docs/glimmer-t2/boundary.json"),
             Path("tools/tiercel/glimmer_t2_boundary.py"), Path("docs/glimmer-t2/systems.json")}
            <= files, "incomplete launcher")
    info = json.loads((root / "BUILD.json").read_text())
    version = info.get("version") if ordered else VERSION
    digests = DIGESTS
    if ordered:
        require(isinstance(version, str) and version in ORDER_BUILDS, "unknown attention build")
        engine_source, tree, digests = ORDER_BUILDS[version]
    revision = check_release(info, "source", version=version)
    if ordered:
        require({Path("tools/tiercel/glimmer_order_check.py"), ORDER_DATA / "fixtures.json",
                 Path("docs/GLIMMER_ORDER.md"), ORDER_DATA / "README.md",
                 ORDER_DATA / "SHA256SUMS", ORDER_DATA / "audit.py"} <= files, "incomplete attention order checks")
        if version == ORDER_VERSION:
            require({ORDER_DATA / "MEDIUM.md", ORDER_DATA / "medium.py",
                     ORDER_DATA / "records/medium-build.json",
                     ORDER_DATA / "records/medium-sweep.tsv",
                     ORDER_DATA / "records/medium-repeat.tsv",
                     ORDER_DATA / "records/medium-long.json",
                     ORDER_DATA / "records/medium-stock-quick.json",
                     ORDER_DATA / "records/medium-t2-quick.json"} <= files, "incomplete medium-row checks")
        evidence = verify_files(root / ORDER_DATA)
        require({ORDER_DATA / name for name in evidence} <= files, "unlisted attention evidence")
        require(info.get("engine_source") == engine_source and info.get("glimmer_tree") == tree,
                "wrong Glimmer source")
        require(info.get("attention_order") == {"default": "auto", "experiment": "whole"}
                and info.get("adapter_source") == ADAPTER_SOURCE, "wrong attention order profile")
    require(info["base_revision"] == BASE and info["model_source"] == GUFO, "different base revision")
    require(info["default_precision"] == "native" and info["default_passes"] == 1
            and info["gpu"] == "gfx1151" and info["dflash_taps"] == [1, 13, 41, 53, 65]
            and info["pass_two"] == [18, 34] and info["default_adapter"] is None,
            "unexpected deployment settings")
    for exe, digest in digests.items():
        name = Path("bin") / exe
        require(name in files and info["binaries"][exe] == digest and sha(root / name) == digest,
                f"unverified {exe}")
    require(not any(p.suffix in (".safetensors", ".pt", ".gguf") for p in files), "unexpected weights")
    print(f"Both workers match v{version} at {revision}. The native single-pass worker is the default.")
    return revision


def check_adapter(folder, revision):
    files = verify_files(folder)
    expected = {"ADAPTER.json", "adapter.json", "adapter.safetensors", "README.md",
                "LICENSE", "USAGE_POLICY.md", "LICENSE.basalt"}
    require(files == {Path(f) for f in expected}, "unexpected adapter manifest contents")
    meta = json.loads((folder / "ADAPTER.json").read_text())
    require(check_release(meta, "code") == revision, "adapter and runtime source revisions differ")
    require(meta["label"] == "pilotA" and meta["step"] == 150, "different adapter checkpoint")
    require(meta["base_revision"] == BASE and meta["worker_sha256"] == DIGESTS[LOOP],
            "adapter target mismatch")
    path = folder / "adapter.safetensors"
    require({Path(path.name), Path("adapter.json")} <= files and
            {p for p in files if p.suffix == ".safetensors"} == {Path(path.name)},
            "expected one FP32 adapter")
    require(sha(path) == meta["sha256"] == ADAPTER and sha(path.with_suffix(".json")) == CONFIG,
            "adapter or configuration mismatch")
    with path.open("rb") as fd:
        n = struct.unpack("<Q", fd.read(8))[0]
        require(0 < n <= 1 << 20, "invalid header size")
        tensors = json.loads(fd.read(n))
    tensors.pop("__metadata__", None)
    require(len(tensors) == TENSORS, "wrong tensor count")
    intervals = []
    for field in tensors.values():
        size = 4
        require(field["dtype"] == "F32" and field["shape"], "expected FP32 weights")
        for dim in field["shape"]:
            require(type(dim) is int and dim > 0, "invalid weight shape")
            size *= dim
        a, b = field["data_offsets"]
        require(type(a) is int and type(b) is int and b - a == size, "invalid tensor offsets")
        intervals.append((a, b))
    cursor = 0
    for start, end in sorted(intervals):
        require(cursor == start, "payload gap or overlap")
        cursor = end
    require(cursor == 4 * PARAMETERS and path.stat().st_size == 8 + n + cursor,
            "wrong adapter size")
    print(f"{meta['label']} has {TENSORS} tensors and {PARAMETERS:,} FP32 values. SHA-256 {meta['sha256']}")
    return path


def check_plan(root, model, adapter, *, order=None):
    # The offline plan and inspect commands never load the GPU or open a socket.
    for sidecar in ((None, adapter) if adapter is not None else (None,)):
        loop = sidecar is not None
        exe = root / "bin" / (LOOP if loop else STOCK)
        cmd = [sys.executable, "-ISB", str(root / "tools/tiercel/glimmer.py"),
               "--model", str(model), "--plan"]
        if order:
            cmd.extend(["--attention-order", order])
        if loop:
            cmd.extend(["--exe", str(exe), "--loop-adapter", str(sidecar)])
        plan = json.loads(subprocess.check_output(cmd))
        require(Path(plan["exe"]).resolve() == exe.resolve()
                and plan["model_name"] == TARGET + ("-loop2" if loop else "")
                and ("--loop-adapter" in plan["args"]) == loop, "wrong launcher plan")
        text = subprocess.check_output([exe, "--inspect", *plan["args"]], text=True)
        if order:
            require("attention_order=" + order in text.split(), "wrong attention order")
        if loop:
            require("passes=2 visits=68" in text and sha(sidecar) in text, "unexpected loop geometry")
        else:
            require("layers=52" in text and "passes=2" not in text, "wrong native worker")
        print(text.rstrip())
        if adapter is None:
            break


def verify_runtime(root):
    """Select pinned workers, then verify which export the client must load."""
    identity = root / "BUILD.json"
    version = json.loads(identity.read_bytes()).get("version") if identity.is_file() else None
    ordered = isinstance(version, str) and version in ORDER_BUILDS
    revision = check_workers(root, ordered=ordered)
    return ordered, ADAPTER_SOURCE if ordered else revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="directory containing the unpacked sidecar")
    parser.add_argument("--model", type=Path, help="also run CPU inspection of the local Meta INT4 directory")
    args = parser.parse_args()
    ordered, expected = verify_runtime(ROOT)
    path = check_adapter(args.adapter.resolve(), expected) if args.adapter else None
    if args.model:
        check_plan(ROOT, args.model.resolve(), path, order="auto" if ordered else None)
        if ordered:
            check_plan(ROOT, args.model.resolve(), path, order="whole")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, struct.error, subprocess.CalledProcessError) as err:
        raise SystemExit(f"Preview verification failed. {err}") from err
