"""Offline checks for the Goldcrest 2026.12.6 launcher, profile and benchmark."""
from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROL = "a" * 40


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


check = module("decode_check", "maintenance_check.py")
start = module("decode_start", "release/start.py")
bench = module("decode_bench", "bench_decode.py")


class DecodeRelease(unittest.TestCase):
    def manifest(self):
        return check.decode_manifest(ROOT, CONTROL)

    def cli(self, build, *args):
        argv = ["start.py", "--check"]
        for flag in ("--runtime", "--pack", "--native", "--ple", "--mtp"):
            argv.extend([flag, "."])
        with patch("sys.argv", argv + list(args)), redirect_stderr(io.StringIO()):
            return start.cli(build)

    def test_default_and_4k(self):
        for mode, expected in (("wide", check.wide_manifest), ("parallel", check.prefill_manifest)):
            meta = self.manifest()
            opts = self.cli(meta, "--prefill-mode", mode)
            self.assertIsNone(opts.dflash2)
            start.policy_settings(meta["launch"], opts)
            self.assertEqual(meta["launch"], expected(ROOT, CONTROL)["launch"])
        for mode in ("parallel", "serial", "reference"):
            with self.assertRaises(SystemExit):
                self.cli(self.manifest(), "--prefill-mode", mode, "--dflash2", "new.pack")
        with self.assertRaises(SystemExit):
            self.cli(check.wide_manifest(ROOT, CONTROL), "--dflash2", "new.pack")

    def test_pack_and_vocabulary(self):
        meta = self.manifest()
        info, cfg = meta["dflash2"], meta["launch"]
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            pack = state / "test pack"
            pack.write_bytes(b"fixture")
            with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                start.dflash2_settings(cfg, info, pack, state)
            self.assertFalse((state / "dflash2-vocab.bin").exists())
            info["pack_sha256"] = hashlib.sha256(pack.read_bytes()).hexdigest()
            start.dflash2_settings(cfg, info, pack, state)
            vocab = state / "dflash2-vocab.bin"
            self.assertEqual(vocab.stat().st_mode & 0o077, 0)
            ids = struct.unpack("<66856i", vocab.read_bytes())
            self.assertEqual(ids, tuple(range(65536)) + tuple(range(247000, 248320)))
            self.assertEqual(hashlib.sha256(vocab.read_bytes()).hexdigest(), info["vocab_sha256"])
            self.assertEqual(cfg["drafting"], "manual")
            self.assertEqual(cfg["env"]["GOLDCREST_Q4_DFLASH2"], "1")
            args = cfg["args"]
            for key, value in (("--draft", "dflash2"), ("--draft-model", str(pack)), ("--spec", "8"),
                               ("--draft-cap", "8"), ("--draft-fallback", "none"), ("--mtp-draft-vocab", str(vocab))):
                self.assertEqual(args.count(key), 1)
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertNotIn("--draft-conf", args)

    def test_manifest(self):
        def modify(field, value):
            data = self.manifest()
            data["dflash2"][field] = value
            return data
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ref = Path("tools/tiercel/release/qwen4-q8-bf16.json")
            (path / ref.parent).mkdir(parents=True)
            (path / ref).write_bytes((ROOT / ref).read_bytes())
            launch = path / "terminal/serve/fifo_lock.py"
            launch.parent.mkdir(parents=True)
            launch.touch()
            build = path / "BUILD.json"
            build.write_text(json.dumps(self.manifest()))
            with patch.object(check, "digest", return_value=check.WIDE_BINARY):
                with self.assertRaisesRegex(ValueError, "worker"):
                    check.package(path, CONTROL)
            with patch.object(check, "digest", return_value=check.DECODE_BINARY):
                self.assertEqual(check.package(path, CONTROL)["workers"], 1)
                for data in (modify("env", {}), modify("pack_sha256", "9" * 64), modify("vocab_sha256", "")):
                    build.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "profile"):
                        check.package(path, CONTROL)

    def test_release_links_and_identities(self):
        front = (ROOT / "README.md").read_text(encoding="utf-8")
        guide = (ROOT / "docs/QWEN4_DECODE.md").read_text(encoding="utf-8")
        build = self.manifest()
        for page in (front, guide):
            self.assertIn("https://github.com/LeoStehlik/goldcrest/releases/tag/v" + build["revision"], page)
            self.assertNotIn("Niko1221/Strata/releases/latest/download/install.", page)
            self.assertIn("--dflash2", page)
        self.assertIn("docs/QWEN4_DECODE.md", front)
        for value in (build["engine_source"], build["binary_sha256"], build["dflash2"]["pack_sha256"]):
            self.assertIn(value, guide)

    def test_separate_prompt_and_conversation_cache_checks(self):
        verify = module("decode_verify", "qwen4_decode.py")
        pairs, turns = verify.load("cache"), verify.load("conversations")
        with patch("builtins.print"):
            verify.replay(pairs, turns)
            for key, value in (("output_hash", "a" * 64), ("cached", 0), ("finish", "stop")):
                bad = pairs.copy()
                bad[1] = dict(pairs[1], **{key: value})
                with self.assertRaises(ValueError):
                    verify.replay(bad, turns)
            for key, value in (("fresh", 0), ("cached", 1), ("answer_sha256", "a" * 64)):
                bad = turns.copy()
                bad[8] = dict(turns[8], **{key: value})
                with self.assertRaises(ValueError):
                    verify.replay(pairs, bad)


    def test_compare_new_measurements(self):
        verify = module("decode_verify", "qwen4_decode.py")
        sample = [dict(case=k, inputs=n, prompt_hash=prompt, output_hash="a" * 64, output_tokens=3,
                       cap=512, finish="stop", cached=0, first_ns=1, wall_ns=12, gaps_ns=[5, 6])
                  for k, (n, prompt) in bench.INPUTS.items()]
        ref = [dict(r, run="ordinary") for r in sample] + [dict(r, run="mtp-old") for r in sample]
        with patch("builtins.print"):
            verify.compare(sample, ref)
            verify.compare(sample[::-1], ref, mtp=True)
            with self.assertRaisesRegex(ValueError, "six prompts"):
                verify.compare(sample[:-1], ref)
            for key, value in (("cap", 1024), ("prompt_hash", "b" * 64), ("output_hash", "c" * 64),
                               ("cached", 1), ("finish", "length"), ("gaps_ns", [5]), ("wall_ns", 11)):
                bad = sample.copy()
                bad[1] = dict(sample[1], **{key: value})
                with self.assertRaises(ValueError):
                    verify.compare(bad, ref)


    def test_benchmark(self):
        class Worker:
            def __init__(self, response):
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO(response)
        tail = b"T 3\nT 4\nDONE 2 3 1 4 length\n"
        row = bench.request(Worker(tail), "case", [7, 9, 8], 2)
        self.assertEqual(row["output_hash"], bench.digest([3, 4]))
        self.assertEqual(len(row["gaps_ns"]), 1)
        for reply in (b"REUSED 1\n" + tail, tail.replace(b"DONE 2", b"DONE 3"),
                      tail.replace(b"length", b"error"), b"T 3\nDONE 1\n"):
            with self.assertRaises(ValueError):
                bench.request(Worker(reply), "case", [7, 9, 8], 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prose_4k.ids").write_text("1,2,3")
            with self.assertRaisesRegex(ValueError, "differs"):
                bench.prompts(root)


if __name__ == "__main__":
    unittest.main()
