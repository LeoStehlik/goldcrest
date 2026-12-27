#!/usr/bin/env python3
"""Build a reproducible T2 research preview. No publishing or service changes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_loop_check as check

ROOT = check.ROOT
PATHS = [
    "LICENSE", "terminal/strata.py", "terminal/setup.py", "terminal/requirements.txt",
    "terminal/serve", "terminal/strata_cli", "terminal/strata_control", "terminal/data/*.json",
    "terminal/tools/*.py", ":(exclude,glob)terminal/**/test_*.py",
    ":(exclude,glob)terminal/**/tests/**", ":(exclude,glob)terminal/serve/fixtures/**",
    "tools/tiercel/glimmer.py", "tools/tiercel/glimmer_loop_check.py",
    "tools/tiercel/glimmer_weights.py", "tools/tiercel/glimmer_weights.json",
    "tools/tiercel/glimmer_http_check.py", "tools/tiercel/build-glimmer.sh",
    "tools/tiercel/glimmer_termination.py", "tools/tiercel/glimmer_t2_boundary.py",
    "tools/tiercel/glimmer_check.py", "tools/tiercel/glimmer_a4_check.py",
    "tools/tiercel/glimmer_prefill_check.py", "tools/tiercel/glimmer_report.py",
    "tools/tiercel/glimmer_t2_report.py", "tools/tiercel/glimmer_t2_answer.py",
    "docs/bench-results/2026-12-25-glimmer-r52-gfx1151/replay.py",
    "tools/tiercel/package-glimmer-loop.py", "engine/src/muse_glimmer",
    "engine/third_party/*/LICENSE", "engine/third_party/*/NOTICE.md",
    "docs/GLIMMER_T2.md", "docs/glimmer-t2",
]
FLAGS = ("GLIMMER", "GFX1151_PREFILL", "GFX1151_STAGE", "GFX1151_TAIL", "GFX1151_WAVE")


def manifest(folder):
    lines = []
    for p in sorted(folder.rglob("*")):
        check.require(not p.is_symlink(), "unexpected symlink")
        name = p.relative_to(folder).as_posix()
        check.require("\n" not in name and "\\" not in name, "unexpected file name")
        if p.is_file():
            lines.append(f"{check.sha(p)}  {name}\n")
        p.chmod(0o755 if p.is_dir() or p.stat().st_mode & stat.S_IXUSR else 0o644)
    folder.chmod(0o755)
    path = folder / "SHA256SUMS"
    path.write_text("".join(lines))
    path.chmod(0o644)


def bundle(folder, dest):
    name = folder.name + ".tar.gz"
    tar = folder.parent / name
    # Use a fixed order, owner, mode and timestamp across build directories.
    with tar.open("xb") as output:
        with subprocess.Popen(["tar", "--sort=name", "--format=gnu", "--owner=0", "--group=0",
                               "--numeric-owner", "--mtime=@0", "-C", folder.parent, "-cf", "-", folder.name],
                              stdout=subprocess.PIPE, env=dict(os.environ, LC_ALL="C")) as pack:
            subprocess.run(["gzip", "-n", "-6"], stdin=pack.stdout, stdout=output, check=True)
            pack.stdout.close()
            check.require(pack.wait() == 0, "could not archive package")
    digest = check.sha(tar)
    with (dest / name).open("xb") as output, tar.open("rb") as src:
        shutil.copyfileobj(src, output)
    with (dest / (name + ".sha256")).open("x") as f:
        f.write(f"{digest}  {name}\n")
    check.require(check.sha(dest / name) == digest, "archive copy differs")
    print(digest, name)


def runtime(args, revision, dest):
    version = check.TEXT_VERSION if args.ordered else check.VERSION
    digests = check.TEXT_DIGESTS if args.ordered else check.DIGESTS
    for directory, on, worker in [(args.native, False, check.STOCK), (args.loop, True, check.LOOP)]:
        cache = (directory / "CMakeCache.txt").read_text().splitlines()
        for option in (*FLAGS, "LOOP_EXPERIMENT", "LONG_SEGMENTS"):
            enabled = option in FLAGS or (option == "LOOP_EXPERIMENT" and on)
            expect = f"STRATA_MUSE_{option}:BOOL={'ON' if enabled else 'OFF'}"
            check.require(expect in cache, f"need {expect}")
        check.require(check.sha(directory / worker) == digests[worker], "worker differs")
    dest.mkdir()
    with tempfile.TemporaryFile() as tmp:
        subprocess.run(["git", "archive", revision, *PATHS], stdout=tmp, cwd=ROOT, check=True)
        tmp.seek(0)
        subprocess.run(["tar", "--no-same-owner", "--no-same-permissions", "-xf", "-", "-C", dest],
                       stdin=tmp, check=True)
    subprocess.run(["cmake", "--install", args.loop, "--prefix", dest], check=True)
    shutil.copy2(args.native / check.STOCK, dest / "bin" / check.STOCK)
    guide = (dest / "docs" / ("GLIMMER_ORDER.md" if args.ordered else "GLIMMER_T2.md")).read_text(encoding="utf-8")
    if args.ordered:
        guide = guide.replace("](bench-results/", "](docs/bench-results/").replace(
            "](GLIMMER_T2.md)", "](docs/GLIMMER_T2.md)")
    (dest / "README.md").write_text(guide.replace("](glimmer-t2/", "](docs/glimmer-t2/"), encoding="utf-8")
    identity = dict(version=version, tag="v" + version, upstream_base=check.UPSTREAM,
                    source=revision, base_revision=check.BASE, model_source=check.GUFO,
                    binaries=digests, gpu="gfx1151", backend="hip", arch="muse_glimmer",
                    status="preview" if args.ordered else "experimental", prefill="gfx1151-r5-native", default_precision="native",
                    default_passes=1, default_adapter=None, pass_two=[18, 34],
                    dflash_taps=[1, 13, 41, 53, 65], kv_dtype="int4_global_f16_window")
    if args.ordered:
        tree = subprocess.check_output(
            ["git", "rev-parse", revision + ":engine/src/muse_glimmer"], cwd=ROOT, text=True).strip()
        check.require(tree == check.TEXT_TREE, "worker sources differ from the measured build")
        identity.update(attention_order=check.TEXT_PROFILE,
                        adapter_source=check.ADAPTER_SOURCE, engine_source=check.TEXT_SOURCE,
                        glimmer_tree=tree)
    (dest / "BUILD.json").write_text(json.dumps(identity, indent=2) + "\n")
    manifest(dest)
    check.check_workers(dest, ordered=args.ordered)


def sidecar(args, revision, dest):
    checkpoint = args.adapter.resolve(strict=True)
    record = json.loads((checkpoint.parent / "manifest.json").read_text())
    check.require(checkpoint.suffix == ".safetensors" and
                  record["files"][checkpoint.name] == check.sha(checkpoint) and
                  record["files"][checkpoint.with_suffix(".json").name] == check.CONFIG,
                  "export does not match training record")
    meta = json.loads(args.receipt.read_text())
    check.require(meta["selected_sha256"] == check.sha(checkpoint)
                  and meta["selected"]["step"] == record["step"]
                  and meta["recipe"]["base"] == check.BASE,
                  "not the declared development selection")
    label = meta["name"]
    check.require(label == "pilotA" and record["step"] == 150 and check.sha(checkpoint) == check.ADAPTER,
                  "this release needs the selected local checkpoint")
    dest.mkdir()
    shutil.copyfile(checkpoint, dest / "adapter.safetensors")
    shutil.copyfile(checkpoint.with_suffix(".json"), dest / "adapter.json")
    shutil.copyfile(args.basalt_license, dest / "LICENSE.basalt")
    weights = json.loads((ROOT / "tools/tiercel/glimmer_weights.json").read_text())["INT4"]
    for file in ("LICENSE", "USAGE_POLICY.md"):
        check.require(check.sha(args.model / file) == weights["files"][file]["sha256"], "base notices differ")
        shutil.copyfile(args.model / file, dest / file)
    provenance = dict(version=check.VERSION, tag=check.TAG, upstream_base=check.UPSTREAM,
                      label=label, step=record["step"], sha256=check.sha(checkpoint),
                      worker_sha256=check.DIGESTS[check.LOOP], base_revision=check.BASE,
                      code=revision, base_model=weights["repo"], training_recipe=meta["recipe"],
                      training_data_sha256=meta["train"], learning_rates_sha256=meta["lr_schedule"],
                      trainer_log_sha256=meta["run"], selection=meta["selected"],
                      scope="Experimental sidecar only. No base weights or optimizer state.")
    (dest / "ADAPTER.json").write_text(json.dumps(provenance, indent=2) + "\n")
    docs = ROOT / "docs/glimmer-t2"
    shutil.copyfile(docs / "ADAPTER.md", dest / "README.md")
    manifest(dest)
    check.check_adapter(dest, revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="native single-pass build directory")
    parser.add_argument("--loop", type=Path, required=True, help="T2 build directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="official INT4 directory for CPU inspection")
    parser.add_argument("--adapter", type=Path, help="select one verified training export")
    parser.add_argument("--receipt", type=Path, help="verified selection record for the adapter")
    parser.add_argument("--basalt-license", type=Path)
    parser.add_argument("--ordered", type=Path, metavar="OLD_ADAPTER",
                        help="package the text release and verify the existing v2026.12.1 adapter")
    args = parser.parse_args()
    version = check.VERSION
    if args.ordered:
        if args.adapter or args.receipt or args.basalt_license:
            parser.error("--ordered uses the published sidecar without repackaging it")
        check.check_adapter(args.ordered.resolve(), check.ADAPTER_SOURCE)
        version = check.TEXT_VERSION
        PATHS.extend(["CITATION.cff", "tools/tiercel/glimmer_order_compare.py",
                      "tools/tiercel/glimmer_order_check.py", "docs/GLIMMER_ORDER.md",
                      check.ORDER_DATA.as_posix()])
    if args.adapter and not (args.receipt and args.basalt_license):
        parser.error("--adapter needs --receipt and --basalt-license")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--exit-code", rev, "--", *PATHS], cwd=ROOT, check=True)
    args.out.mkdir(exist_ok=True, parents=True)
    name = f"skeptikal-strata-{version}-glimmer-1.5-t2-linux-x86_64-gfx1151"
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        dest = Path(temp) / name
        runtime(args, rev, dest)
        cmd = [sys.executable, "-ISB", dest / "tools/tiercel/glimmer_loop_check.py", "--model", args.model]
        if args.ordered:
            cmd += ["--adapter", args.ordered.resolve()]
        if args.adapter:
            adapter = Path(temp) / f"glimmer-t2-{check.VERSION}-muse-1.5-int4-adapter"
            sidecar(args, rev, adapter)
            cmd += ["--adapter", adapter]
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, "-ISB", dest / "tools/tiercel/glimmer_t2_report.py"],
                       check=True)
        subprocess.run([sys.executable, "-ISB", dest / "docs/glimmer-t2/serving-audit.py"], check=True)
        subprocess.run([sys.executable, "-ISB", dest / "tools/tiercel/glimmer_t2_boundary.py"], check=True)
        if args.ordered:
            subprocess.run([sys.executable, "-ISB", dest / check.ORDER_DATA / "audit.py"],
                           check=True)
        bundle(dest, args.out)
        if args.adapter:
            bundle(adapter, args.out)


if __name__ == "__main__":
    main()
