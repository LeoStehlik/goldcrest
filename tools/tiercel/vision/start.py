#!/usr/bin/env python3
"""Add the Qwen4 image reader to a verified Goldcrest v2027.1.1 HTTP launch."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LAUNCHER = "539b04177742d15f8e0572b89933e939bfd8400fb2a99bcf19a105a1c89dc380"
BUILD = "a832c7a2907c94a44c7f0733325cf7aaf88c3bb437613e4c119a035a76935885"
PROJECTOR = "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"
PROJECTOR_BYTES = 902822144


def load_release(root):
    # This adapter uses the launcher API of one specific download.
    for name, digest in (("start.py", LAUNCHER), ("BUILD.json", BUILD)):
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Expected the original Goldcrest v2027.1.1 Qwen4 {name} in {root}. "
                             "Extract vision/ inside the verified release.")
    spec = importlib.util.spec_from_file_location("goldcrest_20270101", root / "start.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    return release


def reader(path, runtime, gpu):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit(f"Missing or non-executable reader: {path}. Check vision/SHA256SUMS and file permissions.")
    libraries = os.pathsep.join(filter(None, (str(runtime), os.getenv("LD_LIBRARY_PATH"))))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", "GOLDCREST_"))}
    env["LD_LIBRARY_PATH"] = libraries
    try:
        version = subprocess.run([path, "--version"], env=env, text=True, capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Cannot start {path}: {exc}") from exc
    expected = "strata-vision hip (GPU architectures: gfx1151)" if gpu else "strata-vision"
    if version.returncode or version.stdout.strip() != expected:
        hint = " Check --runtime or use --cpu for image encoding." if gpu else ""
        raise SystemExit(f"Expected {expected} from {path}.{hint} {version.stderr.strip()}")
    return path


def enable(release, launch, args, projector, cpu):
    if args.stdio or args.exe:
        raise SystemExit("Vision requires the packaged HTTP worker. Omit --stdio and --exe.")
    args.mmproj = release.require(projector.expanduser().resolve(), PROJECTOR, PROJECTOR_BYTES)
    runtime = args.runtime.expanduser().resolve()
    args.cpu_reader = reader(HERE / "bin/strata-vision", runtime, False)
    args.image_reader = args.cpu_reader if cpu else reader(HERE / "bin/strata-vision-hip", runtime, True)
    # The release resolves all Path arguments after parsing. Keep paths out of
    # format strings so spaces and braces in directory names work unchanged.
    launch["vision"] = dict(exe="{image_reader}", cpu_exe="{cpu_reader}", model="{native}",
                            mmproj="{mmproj}", gpu=not cpu, max_tokens=1024)
    launch["args"].append("--vision")
    print(f"Vision: {args.image_reader.name}, up to 1024 image tokens, {args.mmproj}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     usage="%(prog)s --mmproj FILE [--cpu] [--check] <start.py options>",
                                     epilog="Run python start.py --help in the base folder for the model, "
                                            "runtime, port and optional --dflash2 arguments.")
    parser.add_argument("--mmproj", type=Path, required=True, help="Qwen4-35B-A3B mmproj-BF16.gguf")
    parser.add_argument("--cpu", action="store_true", help="encode images on the CPU (text still uses HIP)")
    options, rest = parser.parse_known_args()
    release = load_release(BASE)
    parse_base = release.cli

    def parse_with_vision(meta):
        args = parse_base(meta)
        enable(release, meta["launch"], args, options.mmproj, options.cpu)
        return args

    # Extend only the private module loaded above. The original launcher still
    # verifies the worker, resolves MTP/DFlash2 and writes the private profile.
    release.cli = parse_with_vision
    sys.argv[1:] = rest
    release.main()


if __name__ == "__main__":
    main()
