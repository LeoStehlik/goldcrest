"""Offline checks for the model-specific Goldcrest Flash-Next archive."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


CHECK = module(HERE / "maintenance_check.py")
START = module(HERE / "release/start_flash_next.py")
SOURCE = "f" * 40


class Release(unittest.TestCase):
    def setUp(self):
        self.info = CHECK.flash_decode_manifest(ROOT, SOURCE)
        self.args = ["start.py", "--runtime", "lib", "--pack", "pack", "--native", "model",
                     "--adapter", "adapter", "--draft", "draft"]

    def test_opt_in_image_reader(self):
        for extra in ([], ["--fast-decode"]):
            with mock.patch.object(sys, "argv", self.args + extra):
                self.assertIsNone(START.cli(self.info).mmproj)
            with mock.patch.object(sys, "argv", self.args + extra + ["--mmproj", "image file", "--check"]):
                self.assertEqual(START.cli(self.info).mmproj, Path("image file"))
        for extra in (["--stdio"], ["--exe", "other"]):
            with mock.patch.object(sys, "argv", self.args + extra + ["--mmproj", "file"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    START.cli(self.info)

    def test_vision_files_and_flags(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "{runtime files}"
            folder.mkdir()
            gpu, cpu, mm = (folder / f for f in ("strata-vision-hip", "strata-vision", "mmproj"))
            for k, path in enumerate((gpu, cpu, mm)):
                path.write_bytes(bytes([k]))
                path.chmod(0o700)

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            def enable(cfg):
                START.enable_vision(cfg, folder, Path("first"), mm, pin)

            pin = mock.Mock(sha256=digest(mm), size=1)
            with mock.patch.object(START, "GPU_READER", digest(gpu)), mock.patch.object(START, "CPU_READER", digest(cpu)):
                for args in ([], ["--vision"]):
                    cfg = {"args": args}
                    enable(cfg)
                    self.assertEqual(cfg["args"], ["--vision"])
                    self.assertEqual(cfg["vision"], dict(exe=str(gpu), cpu_exe=str(cpu), mmproj=str(mm),
                                                         model="first", gpu=True, max_tokens=1024))
                gpu.chmod(0o600)
                with self.assertRaisesRegex(SystemExit, "executable"):
                    enable({"args": []})
                gpu.chmod(0o700)
                for path in (gpu, cpu, mm):
                    data = path.read_bytes()
                    path.write_bytes(b"x")
                    with self.assertRaisesRegex(SystemExit, "SHA-256"):
                        enable({"args": []})
                    path.write_bytes(data)

    def test_images_change_with_a_fixed_prompt(self):
        images = module(HERE / "flash_next_images.py")
        calls = []

        def request(path, data=None):
            if path == "/v1/models":
                return {"data": [{"id": images.MODEL, "architecture": {"input_modalities": ["text", "image"]}}]}
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(data["model"], self.info["launch"]["model_name"])
            calls.append(data["messages"])
            answer = "Red." if len(calls) % 2 else "blue"
            return {"choices": [{"message": {"content": answer}}]}

        with contextlib.redirect_stdout(io.StringIO()):
            images.check(request)
        self.assertEqual(calls[:2], calls[2:])
        self.assertNotEqual(calls[0], calls[1])
        self.assertEqual(calls[0][0]["content"][1], calls[1][0]["content"][1])

    def test_reject_text_only_and_stale_answers(self):
        images = module(HERE / "flash_next_images.py")
        for model in (images.MODEL, "qwen4-35b-a3b-q8_0"):
            with self.assertRaisesRegex(SystemExit, "mmproj"):
                images.check(lambda path: {"data": [{"id": model}]})
        fixed = mock.Mock(side_effect=[
            {"data": [{"id": images.MODEL, "architecture": {"input_modalities": ["image"]}}]},
            {"choices": [{"message": {"content": "red"}}]},
            {"choices": [{"message": {"content": "red"}}]},
        ])
        with self.assertRaisesRegex(SystemExit, "blue"), contextlib.redirect_stdout(io.StringIO()):
            images.check(fixed)

    def test_names_and_pins(self):
        m = self.info
        self.assertEqual(m["release_name"], "Goldcrest v2027.1.2 · Qwen3.8 Flash-Next")
        self.assertEqual(m["archive"], "goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2")
        self.assertEqual(m["revision"], "2027.1.2")
        self.assertEqual(m["build"], "qwen3.8-flash-next-t2")
        self.assertEqual(m["control_source"], SOURCE)
        self.assertRegex(m["engine_source"], r"^[0-9a-f]{40}$")
        self.assertNotEqual(m["engine_source"], CHECK.FLASH_SOURCE)
        self.assertNotEqual(m["binary_sha256"], CHECK.FLASH)
        self.assertNotEqual(m["binary_sha256"], CHECK.SUSTAIN_BINARY)
        self.assertEqual(m["launch"], CHECK.qwen_manifest(ROOT, "flash-next-t2", SOURCE)["launch"])
        assets = json.loads((HERE / "flash_next_files.json").read_bytes())
        draft = next(v for k, v in assets.items() if k.startswith("dflash2/"))
        self.assertEqual(m["flash_decode"]["pack_sha256"], draft["sha256"])
        self.assertEqual(m["flash_decode"]["projection_sha256"], assets["projection"]["sha256"])
        self.assertEqual(m["flash_decode"]["projection_bytes"], assets["projection"]["bytes"])

    def test_version_needs_no_runtime(self):
        text = io.StringIO()
        with mock.patch.object(sys, "argv", ["start.py", "--version"]), contextlib.redirect_stdout(text):
            with self.assertRaises(SystemExit) as result:
                START.cli(self.info)
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(text.getvalue().strip(), self.info["release_name"])

    def test_flash_archive_rejects_mixed_models(self):
        with tempfile.TemporaryDirectory() as dest:
            root = Path(dest)
            manifest = root / "BUILD.json"
            files = ("terminal/serve/fifo_lock.py", "data/LICENSE-Qwen.txt", "data/NOTICE.txt",
                     "bin/strata", self.info["flash_decode"]["projection"])
            for rel in files:
                f = root / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()
            table = root / files[-1]
            with table.open("wb") as stream:
                stream.truncate(self.info["flash_decode"]["projection_bytes"])
            profile = root / "tools/tiercel/release/flash-next-t2.json"
            profile.parent.mkdir(parents=True)
            profile.write_bytes((HERE / "release" / profile.name).read_bytes())
            pins = {table: CHECK.FLASH_DECODE_TABLE, root / "data/LICENSE-Qwen.txt": CHECK.FLASH_DECODE_LICENSE,
                    root / "bin/strata": CHECK.FLASH_DECODE_BINARY}
            manifest.write_text(json.dumps(self.info), encoding="utf-8")
            with mock.patch.object(CHECK, "digest", side_effect=pins.__getitem__):
                self.assertEqual(CHECK.package(root, SOURCE)["workers"], 1)
                for key, value in (("engine_source", CHECK.SUSTAIN_SOURCE), ("archive", "qwen4"),
                                   ("build", "qwen4-q8-bf16"), ("binary_sha256", CHECK.SUSTAIN_BINARY)):
                    with self.subTest(key=key):
                        manifest.write_text(json.dumps(dict(self.info, **{key: value})), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "profile"):
                            CHECK.package(root, SOURCE)
                manifest.write_text(json.dumps(self.info), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Control"):
                    CHECK.package(root, "d" * 40)
                for f, msg in ((root / "bin/strata", "worker"), (table, "projection"),
                               (root / "data/LICENSE-Qwen.txt", "notices")):
                    with self.subTest(file=f), mock.patch.dict(pins, {f: "0" * 64}):
                        with self.assertRaisesRegex(ValueError, msg):
                            CHECK.package(root, SOURCE)
                table.write_bytes(b"partial")
                with self.assertRaisesRegex(ValueError, "projection"):
                    CHECK.package(root, SOURCE)

    def test_flash_launcher_in_archive_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "tools/tiercel/release"
            nested.mkdir(parents=True)
            (nested / "start.py").write_bytes((HERE / "release/start.py").read_bytes())
            script = root / "start.py"
            script.write_bytes((HERE / "release/start_flash_next.py").read_bytes())
            (root / "BUILD.json").write_text(json.dumps(self.info), encoding="utf-8")
            cmd = [sys.executable, "-ISB", script, "--version"]
            self.assertEqual(subprocess.check_output(cmd, text=True).strip(), self.info["release_name"])
            (root / "BUILD.json").write_text(json.dumps(dict(self.info, geometry="q4_lite")), encoding="utf-8")
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("matching Goldcrest Flash-Next", bad.stderr)

    def test_shard_identity_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            files, manifest = [], {}
            for i in range(1, 5):
                data = str(i).encode("ascii") * i
                f = Path(tmp) / f"model-{i:05d}-of-00004.gguf"
                f.write_bytes(data)
                files.append(f)
                manifest["UD-Q4_K_XL/" + f.name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            START.check_shards(files[0], manifest)
            files[3].write_bytes(b"4")
            with self.assertRaisesRegex(SystemExit, "4 bytes"):
                START.check_shards(files[0], manifest)
            files[0].write_bytes(b"x")
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                START.check_shards(files[0], manifest)

    def test_explicit_opt_in(self):
        for opts, enabled in (([], False), (["--fast-decode"], True)):
            with mock.patch.object(sys, "argv", self.args + opts):
                args = START.cli(self.info)
            self.assertEqual(args.fast_decode, enabled)
            self.assertEqual(args.state_dir, Path.home() / ".local/state/goldcrest/2027.1.2")
        old = CHECK.qwen_manifest(ROOT, "flash-next-t2", SOURCE)
        with mock.patch.object(sys, "argv", self.args):
            self.assertFalse(hasattr(START.base.cli(old), "fast_decode"))
        for profile, extra in ((old, []), (self.info, ["--hybridspec"]), (self.info, ["--loop-vhead-order", "asis"])):
            with mock.patch.object(sys, "argv", self.args + ["--fast-decode"] + extra):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    START.cli(profile)

    def test_draft_replacement_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(START, "ROOT", Path(tmp)):
            info = self.info["flash_decode"].copy()
            table = Path(tmp) / info["projection"]
            table.parent.mkdir()
            table.write_bytes(b"test")
            draft = Path(tmp) / "draft"
            draft.write_bytes(b"pack")
            info.update(projection_bytes=4, projection_sha256=hashlib.sha256(b"test").hexdigest(),
                        pack_sha256=hashlib.sha256(b"pack").hexdigest())
            cfg = copy.deepcopy(self.info["launch"])
            START.flash_decode_settings(cfg, info, draft)
            self.assertEqual(cfg["drafting"], "manual")
            self.assertEqual(cfg["env"]["GOLDCREST_FLASH_T2"], "1")
            self.assertEqual(cfg["env"]["GOLDCREST_FLASH_PROJECTION"], str(table))
            self.assertEqual(cfg["env"]["STRATA_DF2_HEAD"], "native")
            self.assertEqual(cfg["env"]["STRATA_LOOP_VHEAD_ORDER"], "tiled")
            self.assertEqual(START.flag(cfg["args"], "--draft-model"), str(draft))
            self.assertEqual(START.flag(cfg["args"], "--draft-fallback"), "none")
            self.assertEqual(START.flag(cfg["args"], "--spec"), "8")
            self.assertEqual(START.flag(cfg["args"], "--loop-passes"), "2")
            self.assertIn("--ssd-experts", cfg["args"])
            for name in ("--mtp", "--mtp-draft-vocab", "--draft-conf", "--spec-min-p"):
                self.assertNotIn(name, cfg["args"] + cfg["user_args"])
            self.assertNotIn("GOLDCREST_FLASH_T2", self.info["launch"]["env"])
            for invalid in (dict(info, projection="elsewhere"), dict(info, projection_bytes=3),
                            dict(info, pack_sha256="b" * 64), dict(info, projection_sha256="c" * 64)):
                with self.assertRaises(SystemExit):
                    START.flash_decode_settings(copy.deepcopy(self.info["launch"]), invalid, draft)
            table.write_bytes(b"Test")
            with self.assertRaises(SystemExit):
                START.flash_decode_settings(copy.deepcopy(self.info["launch"]), info, draft)


if __name__ == "__main__":
    unittest.main()
