"""Launcher behaviour and pinned-worker identity for Goldcrest Qwen4 2026.12.5."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


check = module("maintenance_check", "maintenance_check.py")
start = module("q4_start", "release/start.py")
CONTROL = "a" * 40
KEYS = tuple("STRATA_HALO_Q4_" + suffix for suffix in ("EXPERT_WMMA", "GATES", "SIDE_Z", "SIDE_SHARED", "WIDE", "RESIDENT"))


class GoldcrestTests(unittest.TestCase):
    def test_repeated_boundary_name_checks_each_cold_record(self):
        report = module("q4_report", "qwen4_goldcrest.py")
        cold = dict(name="edge4097-cold", n=4097, prompt="a" * 64, ids=[22],
                    scores="b" * 64, lp="c" * 64, reuse=0)
        warm = dict(cold, name="edge4097-warm", reuse=4096)
        # A lookup by name alone would compare both returns with the second cold record.
        rows = [dict(cold, scores="d" * 64), warm, cold, warm]
        with self.assertRaisesRegex(ValueError, "scores mismatch"):
            report.pairs(rows, 2, 2)
        with self.assertRaisesRegex(ValueError, "missing preceding"):
            report.pairs([warm, cold], 1, 1)
        with self.assertRaisesRegex(ValueError, "duplicate cold"):
            report.pairs([cold, cold, warm], 1, 1)
        with self.assertRaisesRegex(ValueError, "unpaired cold"):
            report.pairs([cold, warm, cold], 1, 1)
        second = dict(cold, scores="f" * 64)
        with patch("builtins.print"):
            report.pairs([cold, warm, second, dict(warm, scores=second["scores"])], 2, 2)

    def manifest(self):
        return check.wide_manifest(HERE.parents[1], CONTROL)

    def options(self, *args):
        build = self.manifest()
        argv = ["start.py", "--check"]
        for flag in ("--runtime", "--pack", "--native", "--ple", "--mtp"):
            argv.extend([flag, "."])
        with patch("sys.argv", argv + list(args)):
            parsed = start.cli(build)
        start.policy_settings(build["launch"], parsed)
        return build["launch"]

    def test_default_and_replay(self):
        default = self.options()
        self.assertEqual(default, self.options("--prefill-mode", "wide"))
        self.assertEqual(default, self.manifest()["launch"])
        for flag, value in (("--prefill", "32768"), ("--expert-cache", "10240"), ("--ple-io", "ram")):
            args = default["args"]
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], value)
        for key in KEYS:
            self.assertEqual(default["env"][key], "1")
        self.assertEqual(default["env"]["STRATA_HALO_Q4_ORDERED"], "padded")
        self.assertEqual(self.options("--prefill-mode", "parallel"),
                         check.prefill_manifest(HERE.parents[1], CONTROL)["launch"])
        for flags in (["--verify-gates"], ["--replay", "off"], ["--replay", "cold"], ["--hc-down", "library"],
                      ["--hc-inject", "verify"], ["--no-fused-router"], ["--persist-conversations"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, "prefill-mode parallel"):
                self.options(*flags)
        for mode in ("serial", "reference"):
            self.assertNotIn("STRATA_HALO_Q4_WIDE", self.options("--prefill-mode", mode)["env"])

    def test_declines_wrong_binary_or_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "tools/tiercel/release"
            data.mkdir(parents=True)
            (root / "terminal/serve").mkdir(parents=True)
            (root / "terminal/serve/fifo_lock.py").touch()
            file = "qwen4-q8-bf16.json"
            (data / file).write_bytes((HERE / "release" / file).read_bytes())
            loc = root / "BUILD.json"
            build = self.manifest()
            loc.write_text(json.dumps(build))
            with patch.object(check, "digest", return_value=check.FAST_BINARY):
                with self.assertRaisesRegex(ValueError, "worker"):
                    check.package(root, CONTROL)
            with patch.object(check, "digest", return_value=check.WIDE_BINARY):
                self.assertEqual(check.package(root, CONTROL)["workers"], 1)
                for key in KEYS:
                    mutated = self.manifest()
                    mutated["launch"]["env"][key] = "0"
                    loc.write_text(json.dumps(mutated))
                    with self.assertRaisesRegex(ValueError, "profile"):
                        check.package(root, CONTROL)

    def test_rebuild_must_contain_wide_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "worker"
            env = {"STRATA_HALO_Q4_WIDE": "1"}
            f.write_bytes(b"STRATA_HALO_Q4_WIDE")
            with self.assertRaisesRegex(SystemExit, "wide prefill"):
                start.check_qwen4_binary(f, env)
            f.write_bytes(b"Goldcrest: gfx1151 resident prefill")
            start.check_qwen4_binary(f, env)


if __name__ == "__main__":
    unittest.main()
