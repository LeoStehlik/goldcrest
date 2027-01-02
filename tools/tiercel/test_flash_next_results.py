"""Verify the bundled cold runs and the model-specific download links."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("flash_report", HERE / "flash_next_results.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class Measurements(unittest.TestCase):
    def test_published_runs(self):
        record = report.results()
        self.assertEqual(record["revision"], "2027.1.2")
        self.assertEqual(record["model"], "qwen3.8-flash-next-t2")
        all_fast = record["groups"]["all"]["fast"]
        self.assertEqual(all_fast["equal_replies"], 12)
        self.assertEqual(all_fast["output_tokens"], 6144)
        self.assertEqual(all_fast["gaps"], 6132)
        runs = record["runs"]
        self.assertEqual(all_fast["time_ns"], runs["fast-forward"]["time_ns"] + runs["fast-reverse"]["time_ns"])
        self.assertEqual(all_fast["decode_tps"], 6132e9 / all_fast["time_ns"])
        self.assertEqual(max(runs["fast-forward"]["max_gap_ms"], runs["fast-reverse"]["max_gap_ms"]),
                         all_fast["max_gap_ms"])

    def test_reject_different_inputs_and_incomplete_timing(self):
        name = "fast-forward"
        before = report.read_run(report.DATA / name, name)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "plan.json").write_bytes((report.DATA / name / "plan.json").read_bytes())
            for key, value in (("cap", 256), ("cached", 1), ("prompt_hash", "0" * 64),
                               ("gaps_ns", before[0]["gaps_ns"][:-1])):
                rows = copy.deepcopy(before)
                rows[0][key] = value
                (d / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                with self.subTest(field=key), self.assertRaises(ValueError):
                    report.read_run(d, name)

    def test_guide_distinguishes_downloads(self):
        guide = (ROOT / "docs/FLASH_NEXT_DECODE.md").read_text(encoding="utf-8")
        for text in ((ROOT / "README.md").read_text(encoding="utf-8"), guide):
            for version in ("2027.1.1", "2027.1.2"):
                self.assertIn("https://github.com/LeoStehlik/goldcrest/releases/tag/v" + version, text)
            self.assertIn("--fast-decode", text)
            self.assertIn("Qwen3.8 Flash-Next", text)
        self.assertIn("goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz", guide)
        self.assertIn(report.FLASH_DECODE_BINARY, guide)
        self.assertIn("flash_next_results.py", guide)


if __name__ == "__main__":
    unittest.main()
