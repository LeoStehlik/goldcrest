"""Check the Qwen4 2027.1.1 release without a model or GPU."""
import hashlib
import importlib.util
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


check = module("sustain_check", "maintenance_check.py")
start = module("sustain_start", "release/start.py")
verify = module("sustain_verify", "qwen4_sustain.py")


class SustainedDecode(unittest.TestCase):
    def manifest(self):
        return check.sustain_manifest(ROOT, CONTROL)

    def test_default_and_older_pack(self):
        meta = self.manifest()
        self.assertEqual(meta["launch"], check.decode_manifest(ROOT, CONTROL)["launch"])
        self.assertEqual(meta["dflash2"]["pack_sha256"], check.dflash2_profile()["pack_sha256"])
        self.assertNotIn("GOLDCREST_Q4_SUSTAIN", meta["launch"]["env"])
        self.assertNotIn("DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING", meta["launch"]["env"])
        self.assertEqual(hashlib.sha256(start.dflash2_vocab()).hexdigest(),
                         check.dflash2_profile()["vocab_sha256"])

    def test_projected_vocabulary_and_table(self):
        meta = self.manifest()
        info, cfg = meta["dflash2"], meta["launch"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(start, "ROOT", Path(tmp)):
            state = Path(tmp)
            pack = state / "draft pack"
            pack.write_bytes(b"fixture")
            info["pack_sha256"] = hashlib.sha256(pack.read_bytes()).hexdigest()
            data = state / info["projection"]
            data.parent.mkdir()
            vocab = state / "dflash2-vocab.bin"
            for value, error in ((None, "Missing"), (b"x", "Expected"), (b"x" * 14902912, "SHA-256")):
                if value:
                    data.write_bytes(value)
                with self.assertRaisesRegex(SystemExit, error):
                    start.dflash2_settings(cfg, info, pack, state)
                self.assertFalse(vocab.exists())
            info["projection_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
            with self.assertRaisesRegex(SystemExit, "projection path"):
                start.dflash2_settings(cfg, dict(info, projection="../other"), pack, state)
            with self.assertRaisesRegex(SystemExit, "vocabulary"):
                start.dflash2_settings(cfg, dict(info, vocab_sha256=""), pack, state)
            start.dflash2_settings(cfg, info, pack, state)
            self.assertEqual(vocab.stat().st_mode & 0o077, 0)
            self.assertEqual(struct.unpack("<99624i", vocab.read_bytes()),
                             tuple(range(98304)) + tuple(range(247000, 248320)))
            self.assertEqual(hashlib.sha256(vocab.read_bytes()).hexdigest(), check.SUSTAIN_VOCAB)
            self.assertEqual(cfg["env"]["GOLDCREST_Q4_PROJECTION"], str(data))
            self.assertEqual(cfg["env"]["GOLDCREST_Q4_SUSTAIN"], "1")
            self.assertEqual(cfg["env"]["DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING"], "2")
            self.assertEqual(start.flag(cfg["args"], "--draft"), "dflash2")
            self.assertEqual(start.flag(cfg["args"], "--spec"), "8")
            self.assertEqual(start.flag(cfg["args"], "--mtp-draft-vocab"), str(vocab))

    def test_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = Path("tools/tiercel/release/qwen4-q8-bf16.json")
            (root / ref.parent).mkdir(parents=True)
            (root / ref).write_bytes((ROOT / ref).read_bytes())
            entry = root / "terminal/serve/fifo_lock.py"
            entry.parent.mkdir(parents=True)
            entry.touch()
            build = root / "BUILD.json"
            meta = self.manifest()
            build.write_text(json.dumps(meta))
            data = root / meta["dflash2"]["projection"]
            data.parent.mkdir()
            with self.assertRaisesRegex(ValueError, "projection"):
                check.package(root, CONTROL)
            with data.open("wb") as file:
                file.truncate(14902912)
            with self.assertRaisesRegex(ValueError, "projection"):
                check.package(root, CONTROL)
            with patch.object(check, "digest", side_effect=[check.SUSTAIN_TABLE, check.DECODE_BINARY]):
                with self.assertRaisesRegex(ValueError, "worker"):
                    check.package(root, CONTROL)
            with patch.object(check, "digest", side_effect=[check.SUSTAIN_TABLE, check.SUSTAIN_BINARY]):
                self.assertEqual(check.package(root, CONTROL)["revision"], "2027.1.1")
            for key, value in (("env", {}), ("projection", "../file"), ("vocab_sha256", ""),
                               ("projection_sha256", ""), ("projection_bytes", 0)):
                build.write_text(json.dumps(dict(meta, dflash2=dict(meta["dflash2"], **{key: value}))))
                with self.assertRaisesRegex(ValueError, "profile"):
                    check.package(root, CONTROL)

    def test_previous_worker_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "strata"
            exe.write_bytes(b"GOLDCREST_Q4_DFLASH2")
            with self.assertRaisesRegex(SystemExit, "draft projection"):
                start.check_qwen4_binary(exe, self.manifest()["dflash2"]["env"])


class Evidence(unittest.TestCase):
    def test_published_results(self):
        with patch("builtins.print"):
            verify.verify()

    def test_no_cache_hits_or_missing_intervals_in_timings(self):
        rounds = verify.load("rounds")
        rows = verify.load("timing")
        rows[1]["cached"] = 1
        with self.assertRaisesRegex(ValueError, "cache hit"):
            verify.audit_timing(rows, rounds)
        rows[1]["cached"] = 0
        rows[1]["gaps_ns"].pop()
        with self.assertRaisesRegex(ValueError, "intervals"):
            verify.audit_timing(rows, rounds)

    def test_incomplete_tree_replay(self):
        rounds = verify.load("rounds")
        rounds[1]["offset"] += 1
        with self.assertRaisesRegex(ValueError, "verification step"):
            verify.audit_timing(verify.load("timing"), rounds)

    def test_changed_answer(self):
        answers = verify.load("quality")
        answers[0]["output_hash"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "quality comparison"):
            verify.audit_answers(answers, verify.load("scores"))

    def test_session_reuse(self):
        rows = verify.load("sessions")
        rows[-1]["previous_cached"] += 1
        with self.assertRaisesRegex(ValueError, "different cache reuse"):
            verify.audit_sessions(rows, verify.load("other"))


if __name__ == "__main__":
    unittest.main()
