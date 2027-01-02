"""Offline checks for the Qwen4 HTTP vision add-on. No weights or GPU needed."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RELEASE = "f7467d23dccb86c3ca4f062203f5d1bf63351626"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


vision = module("vision_start", "vision/start.py")
probe = module("vision_check", "vision/check.py")
maintenance = module("vision_maintenance", "maintenance_check.py")


class VisionLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="vision {test} ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = maintenance.sustain_manifest(HERE.parents[1], RELEASE)
        (self.root / "BUILD.json").write_bytes((json.dumps(self.meta, indent=2) + "\n").encode())
        shutil.copyfile(HERE / "release/start.py", self.root / "start.py")
        self.base = vision.load_release(self.root)
        self.options = ["vision/start.py", "--runtime", "rt", "--pack", "pack", "--mtp", "mtp",
                        "--native", "model", "--ple", "ple"]

    def args(self, *extra):
        with patch.object(sys, "argv", self.options + list(extra)):
            return self.base.cli(self.meta)

    def test_base_identity(self):
        self.assertNotIn("--vision", self.meta["launch"]["args"])
        self.assertNotIn("vision", self.meta["launch"])
        for name in ("BUILD.json", "start.py"):
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(SystemExit, "original Goldcrest"):
                vision.load_release(self.root)
            path.write_bytes(original)

    def test_modes(self):
        for cpu in (True, False):
            for draft in ([], ["--dflash2", "pack.bin"]):
                with self.subTest(cpu=cpu, draft=draft):
                    launch = {"args": ["--spec", "3"]}
                    args = self.args("--check", *draft)
                    projector = self.root / "mmproj-BF16.gguf"
                    with patch.object(self.base, "require", return_value=projector) as require, \
                            patch.object(vision, "reader", side_effect=lambda path, rt, gpu: path) as reader, \
                            contextlib.redirect_stderr(io.StringIO()):
                        vision.enable(self.base, launch, args, projector, cpu)
                    require.assert_called_once_with(projector.resolve(), vision.PROJECTOR, 902822144)
                    self.assertEqual(reader.call_count, 1 if cpu else 2)
                    cfg = self.base.resolve(launch, vars(args))
                    self.assertEqual(cfg["args"], ["--spec", "3", "--vision"])
                    self.assertEqual(cfg["vision"], {
                        "exe": str(vision.HERE / ("bin/strata-vision" if cpu else "bin/strata-vision-hip")),
                        "cpu_exe": str(vision.HERE / "bin/strata-vision"), "model": "model",
                        "gpu": not cpu, "max_tokens": 1024, "mmproj": str(projector)})
                    self.assertEqual(bool(args.dflash2), bool(draft))

    def test_bad_projector_and_unsupported_modes(self):
        path = self.root / "wrong.gguf"
        for flags, problem in ((["--stdio"], "HTTP"), (["--exe", "other"], "HTTP"), ([], "Missing")):
            with self.assertRaisesRegex(SystemExit, problem):
                vision.enable(self.base, {}, self.args(*flags), path, False)
        path.write_bytes(b"not the projector")
        with self.assertRaisesRegex(SystemExit, "902822144"):
            vision.enable(self.base, {}, self.args(), path, False)
        with patch.object(vision, "PROJECTOR_BYTES", path.stat().st_size), \
                self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
            vision.enable(self.base, {}, self.args(), path, False)

    def test_reader_preflight(self):
        with self.assertRaisesRegex(SystemExit, "Missing"):
            vision.reader(self.root / "missing", self.root, False)
        with patch.dict(os.environ, {"STRATA_API_KEY": "test-key"}), patch.object(vision.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "strata-vision hip (GPU architectures: gfx1100)"
            with self.assertRaisesRegex(SystemExit, "gfx1151"):
                vision.reader(Path(sys.executable), self.root, True)
            self.assertNotIn("STRATA_API_KEY", run.call_args.kwargs["env"])
            self.assertEqual(run.call_args.kwargs["env"]["LD_LIBRARY_PATH"].split(os.pathsep)[0], str(self.root))


class Probe(unittest.TestCase):
    def test_two_different_images_same_question(self):
        def request(path, data=None):
            if path == "/v1/models":
                return {"data": [{"id": probe.MODEL, "architecture": {"input_modalities": ["text", "image"]}}]}
            self.assertEqual(path, "/v1/chat/completions")
            image, question = data["messages"][0]["content"]
            self.assertEqual(question, questions.setdefault("prompt", question))
            pixels = image["image_url"]["url"]
            observed.append(pixels)
            return {"choices": [{"message": {"content": "blue red" if stale else pixels}}]}

        for stale in (False, True):
            questions, observed = {}, []
            with patch.object(probe, "picture", side_effect=lambda a, b: f"{a}, {b}"), \
                    contextlib.redirect_stdout(io.StringIO()):
                if stale:
                    with self.assertRaisesRegex(SystemExit, "Expected red then blue"):
                        probe.check(request)
                else:
                    probe.check(request)
            self.assertEqual(observed, ["blue, red", "red, blue"])

    def test_text_only(self):
        with self.assertRaisesRegex(SystemExit, "does not advertise images"):
            probe.check(lambda path: {"data": [{"id": probe.MODEL, "architecture": {"input_modalities": ["text"]}}]})


if __name__ == "__main__":
    unittest.main()
