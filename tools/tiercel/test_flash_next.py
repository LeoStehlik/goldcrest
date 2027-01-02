"""Offline checks for the Flash-Next study. No model or HIP driver needed."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("flash_next", HERE / "flash_next.py")
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


class FlashNextStudy(unittest.TestCase):
    def config(self, mode, mmap_only=False):
        files = json.loads((HERE / "flash_next_files.json").read_text())
        paths = {key: Path("/test") / key for key in files}
        return study.launch(mode, paths, Path("/hip"), Path("/run"), mmap_only)

    def test_fast_check_does_not_execute_a_different_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "strata"
            for data in (b"", b"strata 0.1.84", b"Goldcrest Qwen4"):
                exe.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "flash-next-decode"):
                    study.check_fast_worker(exe)
            exe.write_bytes(b"help: Flash-Next T2 opt-in on gfx1151")
            study.check_fast_worker(exe)

    def test_scoped_profile(self):
        with patch.dict("os.environ", {"GOLDCREST_FLASH_T2": "1", "STRATA_UBTREE": "1", "STRATA_DF2_HEAD": "bad"}):
            configs = [self.config(k) for k in ("ordinary", "stock", "fast")]
        for args, env in configs:
            self.assertEqual(args[0], "--serve")
            self.assertNotIn("STRATA_UBTREE", env)
            self.assertEqual(env["STRATA_LOOP_VHEAD_ORDER"], "tiled")
            for key, value in (("loop-passes", "2"), ("expert-cache", "auto"), ("spec", "8"),
                               ("kv", "int8"), ("max-context", "262144"), ("prefill", "16384"),
                               ("conversation-cache-mib", "0"), ("conversation-spill-mib", "0")):
                self.assertEqual(args.count("--" + key), 1)
                self.assertEqual(args[args.index("--" + key) + 1], value)
        for args, env in configs[:2]:
            self.assertNotIn("GOLDCREST_FLASH_T2", env)
            self.assertNotIn("GOLDCREST_FLASH_PROJECTION", env)
            self.assertNotIn("STRATA_DF2_HEAD", env)
        ordinary, stock, fast = (x[0] for x in configs)
        self.assertNotIn("--draft", ordinary)
        self.assertEqual(ordinary[ordinary.index("--suffix-draft") + 1], "0")
        self.assertEqual(ordinary[ordinary.index("--lookup-max-t") + 1], "0")
        self.assertEqual(stock[stock.index("--draft-conf") + 1], "0.35")
        self.assertIn("--mtp-draft-vocab", stock)
        self.assertNotIn("--mtp-draft-vocab", fast)
        self.assertNotIn("--draft-conf", fast)
        self.assertEqual(configs[2][1]["STRATA_DF2_HEAD"], "native")
        self.assertEqual(configs[2][1]["GOLDCREST_FLASH_T2"], "1")
        self.assertEqual(configs[2][1]["GOLDCREST_FLASH_PROJECTION"], "/test/projection")

    def test_stdio_executes_only_the_requested_worker_without_traces(self):
        args, env = self.config("fast")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "new"
            exe = Path(tmp) / "bin"
            with patch.object(study.subprocess, "run") as check, patch.object(study.os, "chdir") as cd, \
                    patch.object(study.os, "execve") as run:
                check.return_value.stdout = b"a stock worker"
                with self.assertRaisesRegex(ValueError, "flash-next-decode"):
                    study.stdio(exe, d, args, env)
                self.assertFalse(d.exists())
                run.assert_not_called()
                check.return_value.stdout = b"Flash-Next T2 opt-in on gfx1151"
                study.stdio(exe, d, args, env)
                cd.assert_called_once_with(d)
                run.assert_called_once()
                path, command, child = run.call_args.args
                self.assertEqual((path, command), (exe, [exe, *args]))
                self.assertNotIn("STRATA_SPEC_TRACE", child)
                self.assertNotIn("STRATA_DRAFT_LOG", child)
                self.assertEqual(child["GOLDCREST_FLASH_T2"], "1")
                self.assertIn("STRATA_SPEC_TRACE", env)
                with self.assertRaises(FileExistsError):
                    study.stdio(exe, d, args, env)
                run.assert_called_once()

    def test_explicit_residency(self):
        files = json.loads((HERE / "flash_next_files.json").read_text())
        paths = {key: Path("/test") / key for key in files}
        for mode in ("stock", "fast", "ordinary"):
            args, env = study.launch(mode, paths, Path("/hip"), Path("/run"), all_experts=True)
            index = args.index("--expert-cache") + 1
            self.assertEqual(args[index], "24576")
            args[index] = "auto"
            self.assertEqual(self.config(mode), (args, env))
        log = "T=2 core=[16,32) vheads=tiled"
        with self.assertRaisesRegex(ValueError, "24576"):
            study.require_mode(log + " expert cache 24575 slots,", "ordinary", all_experts=True)
        study.require_mode(log + " expert cache 24576 slots,", "ordinary", all_experts=True)

    def test_loading_hint(self):
        for mode in ("stock", "fast", "ordinary"):
            args, env = self.config(mode)
            self.assertEqual(args[-1], "--ssd-experts")
            self.assertEqual(self.config(mode, mmap_only=True), (args[:-1], env))

    def test_projection_only_for_fast(self):
        for mode, value in (("stock", "table"), ("ordinary", "table"), ("fast", None)):
            with self.assertRaisesRegex(ValueError, "projection"):
                study.files(Path("/test"), mode, value, False)

    def test_rejects_truncation_and_mutation(self):
        spec = {"bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "projection"
            for data in (b"", b"t", b"Test", b"test0"):
                p.write_bytes(data)
                with self.assertRaises(ValueError):
                    study.validate(p, spec, False)
            p.write_bytes(b"test")
            study.validate(p, spec, True)

    def test_local_source_path(self):
        data = dict(source="part.gguf", rounding="nearest-even", tensors=[{"bytes": 256}])
        digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        spec = {"canonical_sha256": digest}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "compat-bf16.json"
            for name in ("./part.gguf", "model/part.gguf", "/data/models/part.gguf"):
                p.write_text(json.dumps(dict(data, source=name), indent=2))
                study.validate(p, spec, True)
            for change in (dict(source="wrong.gguf"), dict(rounding="other"), dict(tensors=[])):
                p.write_text(json.dumps({**data, **change}))
                with self.assertRaises(ValueError):
                    study.validate(p, spec, False)

    def test_both_tokenizer_exports(self):
        old = b'{"model":"bpe"}'
        current = b'{"model":"bpe","ignore_merges":false}'
        spec = {"bytes": len(old), "sha256": hashlib.sha256(old).hexdigest(),
                "with_ignore_merges_false": {"bytes": len(current), "sha256": hashlib.sha256(current).hexdigest()}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tokenizer.json"
            for data in (old, current):
                p.write_bytes(data)
                study.validate(p, spec, False)
            for data in (current.replace(b"false", b"true "), old + b" ", old.upper()):
                p.write_bytes(data)
                with self.assertRaises(ValueError):
                    study.validate(p, spec, False)

    def test_mode_check(self):
        t2 = "T=2 core=[16,32) vheads=tiled"
        stock = t2 + " DFlash2 drafter on"
        enabled = stock + " Goldcrest: Flash-Next T2 on gfx1151"
        fixed = enabled + " Goldcrest: Flash-Next T2 rank-256 draft"
        fast = fixed + " Goldcrest: Flash-Next T2 adaptive width for greedy requests"
        for mode, log in (("ordinary", t2), ("stock", stock), ("fast", fast)):
            study.require_mode(log, mode)
            for incorrect in (t2, stock, enabled, fixed, fast, log.replace("tiled", "asis")):
                if incorrect != log:
                    with self.assertRaises(ValueError):
                        study.require_mode(incorrect, mode)

    def test_reference_files(self):
        files = json.loads((HERE / "flash_next_files.json").read_text())
        self.assertEqual(files["projection"]["bytes"], 256 * 80 * 34 + 248320 * 8 * 18)
        for key in ("draft_vocab.bin", "expert-profile.bin"):
            study.validate(study.ROOT / "terminal/data" / key, files["control/" + key], False)


if __name__ == "__main__":
    unittest.main()
