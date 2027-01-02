#!/usr/bin/env python3
"""Start the Qwen3.8 Flash-Next release or inspect its command without loading weights."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def shared():
    """Reuse the pinned launcher helpers. The Qwen4 vision add-on checks the original file."""
    location = ROOT / "tools/tiercel/release/start.py" if Path(__file__).name == "start.py" else ROOT / "start.py"
    spec = importlib.util.spec_from_file_location("goldcrest_launch_helpers", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = shared()
require, flag = base.require, base.flag


def cli(meta):
    if meta.get("geometry") != "flash_next" or not meta.get("flash_decode"):
        raise SystemExit("Use the matching Goldcrest Flash-Next T2 archive.")
    p = argparse.ArgumentParser(allow_abbrev=False, description=meta["release_name"] + " • one slot, optional images, 127.0.0.1")
    p.add_argument("--version", action="version", version=meta["release_name"])
    p.add_argument("--runtime", type=Path, required=True, help="directory with the Halo ROCm libraries")
    p.add_argument("--pack", type=Path, required=True, help="iq_pack output directory")
    p.add_argument("--mmproj", type=Path, help="enable still images with the Flash-Next BF16 projector and Halo readers")
    p.add_argument("--native", type=Path, required=True, help="Flash-Next shard 1")
    p.add_argument("--select-long", action=argparse.BooleanOptionalAction, default=None,
                   help="use multi-block QSA selection at the profile's long-context threshold")
    p.add_argument("--attn-v3", action=argparse.BooleanOptionalAction, default=None,
                   help="use the Wave32 INT8 KV attention kernel")
    p.add_argument("--gdsf", action=argparse.BooleanOptionalAction, default=None,
                   help="rank parked conversations by the work saved on reuse")
    p.add_argument("--short-prefix", action=argparse.BooleanOptionalAction, default=None,
                   help="checkpoint short repeated system and tool prefixes in eligible prompts")
    p.add_argument("--fast-decode", action="store_true",
                   help="use the packaged Flash-Next draft projection and adaptive verification width")
    p.add_argument("--loop-vhead-order", choices=("tiled", "asis"),
                   help="tiled matches Flash-Next GDN. asis reproduces the older loader.")
    p.add_argument("--hybridspec", action=argparse.BooleanOptionalAction, default=None,
                   help="select the DFlash2 verify window from observed cost and acceptance")
    p.add_argument("--draft", type=Path, required=True, help="Strata tuned DFlash2 .pack")
    p.add_argument("--adapter", type=Path, required=True, help="ckpt_final.safetensors beside ckpt_final.json")
    p.add_argument("--no-tool-args-as-written", action="store_true",
                   help="HTTP: render tool calls with the original library serialization")
    p.add_argument("--no-thinking-recovery", action="store_true",
                   help="HTTP: disable the one-token recovery and fallback close after early stops")
    p.add_argument("--port", type=int, default=8083)
    default_state = Path.home() / ".local/state/goldcrest" / meta["revision"]
    p.add_argument("--state-dir", type=Path, default=default_state)
    p.add_argument("--exe", type=Path, help="explicit local rebuild instead of the release binary")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="resolve and verify the command without loading weights or serving")
    mode.add_argument("--stdio", action="store_true", help="use engine protocol for local benchmarks, no HTTP")
    a = p.parse_args()
    if a.mmproj and (a.stdio or a.exe):
        p.error("--mmproj requires the packaged HTTP worker. Omit --stdio and --exe.")
    if a.fast_decode and (a.loop_vhead_order == "asis" or a.hybridspec):
        p.error("--fast-decode requires tiled heads and its own width policy. Omit --loop-vhead-order asis and --hybridspec.")
    if not 1 <= a.port <= 65535:
        p.error("port must be in 1..65535")
    return a


def check_shards(first, manifest):
    """The projection fits one specific four-shard output head."""
    expected = sorted((name, spec) for name, spec in manifest.items() if name.startswith("UD-Q4_K_XL/"))
    if len(expected) != 4:
        raise SystemExit("Expected the four Flash-Next UD-Q4_K_XL shards in the manifest.")
    for i, (_, info) in enumerate(expected, 1):
        path = first.with_name(first.name.replace("00001-of-", f"{i:05d}-of-"))
        # Verify the small first shard and every size at startup. The full
        # --hash-all check in flash_next.py reads all four weight files.
        require(path, info["sha256"] if i == 1 else None, info["bytes"])


def flash_decode_settings(cfg, info, draft):
    """Use the native vocabulary without Control adding a pruned copy or a fixed threshold."""
    if info.get("projection") != "data/flash-next-draft-r256.bin":
        raise SystemExit("Incorrect Flash-Next projection path")
    table = require(ROOT / info["projection"], info["projection_sha256"], info["projection_bytes"])
    require(draft, info["pack_sha256"])
    # The normal profile uses these MTP options as inputs to Control's automatic
    # drafting policy. The explicit DFlash2 launch below needs none of them.
    args, mine = cfg["args"], cfg["user_args"]
    for fields, option in ((args, "--spec-min-p"), (args, "--mtp"), (mine, "--draft-conf")):
        i = fields.index(option)
        del fields[i:i + 2]
    args[args.index("--spec") + 1] = "8"
    args.extend(["--draft", "dflash2", "--draft-model", str(draft), "--draft-fallback", "none", "--ssd-experts", "--vision"])
    cfg["env"].update(GOLDCREST_FLASH_T2="1", STRATA_DF2_HEAD="native", GOLDCREST_FLASH_PROJECTION=str(table))
    cfg["drafting"] = "manual"


# Readers in the Halo 0.1.73 runtime listed in the install guide.
CPU_READER = "60bd97f6f9dec0dbc5d08839ba8aaa207565a16c909e89a69cb24d1e370cfbb0"
GPU_READER = "57d508f4653ed2d93d1268d56702171620d636123e2c3307d1e94866f48c376e"


def enable_vision(cfg, runtime, native, projector, pin):
    """Use the verified Flash-Next reader and projector for this HTTP profile only."""
    require(projector, pin.sha256, pin.size)
    cpu = require(runtime / "strata-vision", CPU_READER)
    gpu = require(runtime / "strata-vision-hip", GPU_READER)
    for path in (cpu, gpu):
        if not os.access(path, os.X_OK):
            raise SystemExit(f"Image reader is not executable. Check permissions on {path}")
    if "--vision" not in cfg["args"]:
        cfg["args"].append("--vision")
    cfg["vision"] = dict(exe=str(gpu), cpu_exe=str(cpu), model=str(native), mmproj=str(projector),
                         gpu=True, max_tokens=1024)


def main():
    os.umask(0o077)
    meta = json.loads((ROOT / "BUILD.json").read_text())
    a = cli(meta)
    fast_flash = a.fast_decode
    state = a.state_dir.expanduser().resolve() / meta["build"]
    if fast_flash:
        state = state / "fast-decode"
    base.private_directory(state)
    key = os.environ.pop("STRATA_API_KEY", "").strip()
    if not (a.check or a.stdio or key):
        raise SystemExit("Set STRATA_API_KEY for the local HTTP server.")
    control = ROOT / "terminal"
    require(control / "strata.py")
    paths = {k: v.expanduser().resolve() for k, v in vars(a).items() if isinstance(v, Path)}
    paths.update(state=state, control=control)
    exe = require(paths["exe"] if a.exe else ROOT / "bin/strata", None if a.exe else meta["binary_sha256"])
    runtime = paths["runtime"]
    for lib in ("libamdhip64.so.7", "libhipblas.so.3", "libhipblaslt.so.1", "librocblas.so.5"):
        require(runtime / lib)
    for name in ("dense.bin", "index.txt", "native_experts.txt"):
        require(paths["pack"] / name)
    if not (paths["pack"] / "tokenizer").is_dir():
        raise SystemExit("Missing pack/tokenizer")
    require(paths["native"])
    if not paths["native"].name.endswith("00001-of-00004.gguf"):
        raise SystemExit("Pass the first of four Flash-Next UD-Q4_K_XL shards.")
    if fast_flash:
        check_shards(paths["native"], json.loads((ROOT / "tools/tiercel/flash_next_files.json").read_bytes()))
    else:
        for i in range(2, 5):
            require(paths["native"].with_name(paths["native"].name.replace("00001-of-", f"{i:05d}-of-")))
    require(paths["adapter"], "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602")
    require(paths["adapter"].with_suffix(".json"), "18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7")
    if not fast_flash:
        require(paths["draft"], "4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c")
        require(control / "data/draft_vocab.bin")
    require(control / "data/expert-profile.bin")
    paths["mtp"] = control / "data"  # DFlash2 uses the vocabulary only.
    cfg = base.resolve(meta["launch"], paths)
    base.agent_settings(cfg, a)
    base.policy_settings(cfg, a)
    if fast_flash:
        flash_decode_settings(cfg, meta["flash_decode"], paths["draft"])
    sys.path.insert(0, str(control))
    if a.mmproj:
        from strata_control.pictures import QWEN

        enable_vision(cfg, runtime, paths["native"], paths["mmproj"], QWEN)
        print(f"Flash-Next vision enabled with {paths['mmproj']}", file=sys.stderr)
    cfg.update(exe=str(exe), args_written=cfg["args"].copy(), host="127.0.0.1", port=a.port,
               cwd=str(control), lib_dirs=[str(runtime)], tokenizer=str(paths["pack"] / "tokenizer"),
               log=str(state / "strata.log"))
    # Keep one build's fast-kernel and packing switches out of the other build.
    for name in list(os.environ):
        if name.startswith(("STRATA_", "GOLDCREST_")) or name == "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING":
            del os.environ[name]
    os.environ.update(cfg["env"])
    os.environ.update(STRATA_INSTALL_DIR=str(state), STRATA_NO_HANDOVER="1",
                      LD_LIBRARY_PATH=str(runtime) + (":" + os.environ["LD_LIBRARY_PATH"] if os.getenv("LD_LIBRARY_PATH") else ""))
    for option, expected in (("--geometry", meta["geometry"]), ("--version", meta["engine_version"])):
        probe = subprocess.run([exe, option], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if probe.returncode or expected not in probe.stdout.split():
            raise SystemExit(f"Expected {expected} for {option}. Check runtime, glibc and build.\n{probe.stdout}")
    if a.exe:
        base.check_policy_binary(exe, cfg["env"])
    if fast_flash and a.exe and b"Flash-Next T2 opt-in on gfx1151" not in exe.read_bytes():
        raise SystemExit("Use the flash-next-decode build with --fast-decode.")
    from serve import server
    args = server.engine_args(cfg, str(exe), announce=False)
    pins = {"--kv": "int8", "--spec": "8", "--prefill": "16384"}
    if fast_flash:
        pins.update({"--draft": "dflash2", "--loop-passes": "2", "--draft-model": str(paths["draft"]),
                     "--draft-fallback": "none", "--draft-conf": None, "--mtp-draft-vocab": None,
                     "--spec-min-p": None, "--mtp": None})
        if args.count("--ssd-experts") != 1:
            raise SystemExit("Control changed the Flash-Next expert settings.")
    else:
        pins.update({"--draft": "dflash2", "--loop-passes": "2", "--draft-conf": "0.35",
                     "--draft-model": str(paths["draft"])})
    for name, value in pins.items():
        if args.count(name) != int(value is not None) or flag(args, name) != value:
            raise SystemExit(f"Control resolved {name} to {flag(args, name)}, expected {value}. Check model files and hardware.")
    if a.mmproj and (args.count("--vision") != 1 or flag(args, "--vram-reserve-mib") != "700"):
        raise SystemExit("Control changed the Flash-Next image settings.")
    if a.check:
        print("Checked", meta["release_name"], meta["engine_source"], file=sys.stderr)
        print("HTTP settings", json.dumps({k: cfg[k] for k in ("think_eos_ban", "reasoning_close_retry")}),
              file=sys.stderr)
        print(shlex.join([str(exe), "--serve", *args]))
        print(json.dumps(cfg["env"], sort_keys=True))
        return
    if a.stdio:
        os.execv(exe, [str(exe), "--serve", *args])
    cfg["api_key"] = key
    path = state / "profile.json"
    base.write_private(path, (json.dumps(cfg, indent=2) + "\n").encode())
    os.execv(sys.executable, [sys.executable, str(control / "strata.py"), "serve", "--profile", str(path)])


if __name__ == "__main__":
    main()
