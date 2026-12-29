"""Launcher behaviour and pinned-worker identity for Qwen4 2026.12.4."""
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
KEYS = tuple("STRATA_HALO_Q4_" + suffix for suffix in ("EXPERT_WMMA", "GATES", "SIDE_Z", "SIDE_SHARED"))


class PrefillTests(unittest.TestCase):
    def manifest(self):
        return check.prefill_manifest(HERE.parents[1], CONTROL)

    def options(self, *args):
        build = self.manifest()
        argv = ["start.py", "--check"]
        for flag in ("--runtime", "--pack", "--native", "--ple", "--mtp"):
            argv.extend([flag, "."])
        with patch("sys.argv", argv + list(args)):
            parsed = start.cli(build)
        start.policy_settings(build["launch"], parsed)
        return build["launch"]["env"]

    def test_paths_retain_order_and_model_settings(self):
        old = check.order_manifest(HERE.parents[1], CONTROL)["launch"]
        new = self.manifest()
        self.assertEqual(new["binary_sha256"], check.FAST_BINARY)
        self.assertEqual(new["engine_source"], check.FAST_SOURCE)
        self.assertEqual(new["revision"], "2026.12.4")
        for key in KEYS:
            self.assertEqual(new["launch"]["env"].pop(key), "1")
        self.assertEqual(new["launch"], old)
        for args, flags in (([], "1111"), (["--verify-gates"], "1211"),
                            (["--prefill-mode", "serial"], "1100"),
                            (["--prefill-mode", "serial", "--verify-gates"], "1200"),
                            (["--prefill-mode", "reference"], "0000")):
            with self.subTest(args=args):
                env = self.options(*args)
                self.assertEqual("".join(env.pop(k) for k in KEYS), flags)
                self.assertEqual(env, old["env"])
        with self.assertRaisesRegex(SystemExit, "verify-gates"):
            self.options("--verify-gates", "--prefill-mode", "reference")
        with self.assertRaisesRegex(SystemExit, "replay off"):
            self.options("--persist-conversations")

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
            with patch.object(check, "digest", return_value=check.ORDER_BINARY):
                with self.assertRaisesRegex(ValueError, "worker"):
                    check.package(root, CONTROL)
            with patch.object(check, "digest", return_value=check.FAST_BINARY):
                self.assertEqual(check.package(root, CONTROL)["workers"], 1)
                for key in KEYS:
                    mutated = self.manifest()
                    mutated["launch"]["env"][key] = "0"
                    loc.write_text(json.dumps(mutated))
                    with self.assertRaisesRegex(ValueError, "profile"):
                        check.package(root, CONTROL)

    def test_rebuild_requires_each_enabled_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "worker"
            for key in KEYS:
                f.write_bytes(" ".join(i for i in KEYS if i != key).encode())
                with self.assertRaisesRegex(SystemExit, "prefill-mode"):
                    start.check_qwen4_binary(f, {k: "1" for k in KEYS})
                start.check_qwen4_binary(f, {k: "0" for k in KEYS})


if __name__ == "__main__":
    unittest.main()
