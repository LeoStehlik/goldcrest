"""Detect plausible silent failures in a local Glimmer trace comparison."""

import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_order_compare as trace


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(trace.REFERENCE.read_bytes())

    def test_require_the_long_data_when_requested(self):
        root = Path("example")

        def measured(directory):
            return self.data[directory.relative_to(root).as_posix()]

        with patch.object(trace, "measure", side_effect=measured):
            self.assertEqual(trace.compare(root, self.data), (5, 32, 1808))
            self.assertEqual(trace.compare(root, self.data, True), (5, 39, 1982))
            del self.data["long/cold"]
            with self.assertRaisesRegex(ValueError, "incomplete reference"):
                trace.compare(root, self.data, True)

    def test_matching_final_answer_cannot_hide_event_drift(self):
        root = Path("example")

        def measured(directory):
            out = self.data[directory.relative_to(root).as_posix()].copy()
            if directory == root / "t2-4097-mutant/mutant":
                out["events"] = "0" * 64
            return out

        with (
            patch.object(trace, "measure", side_effect=measured),
            self.assertRaisesRegex(ValueError, "t2-4097-mutant/mutant differs in events"),
        ):
            trace.compare(root, self.data)

    def test_missing_data_fails_closed(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "source/origin missing"),
        ):
            trace.compare(Path(tmp), self.data)

    def test_readback_recomputes_output_digest_and_ignores_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "start.json").write_text(json.dumps({"tap": 41, "info": "setup"}))
            case = root / "example"
            case.mkdir()
            (case / "events").write_bytes(b"row-1 placeholder\n")
            record = dict.fromkeys(trace.FIELDS, 0)
            record.update(
                name="example",
                tokens=1,
                inputs=1,
                fresh=1,
                sha256=sha256(bytes([1, 0, 0, 0])).hexdigest(),
            )
            (case / "record.json").write_text(json.dumps(record))
            (case / "output.json").write_text("[1]")
            expected = trace.measure(case)
            (case / "record.json").write_text(json.dumps(dict(record, wall_ms=999)))
            self.assertEqual(trace.measure(case), expected)
            (case / "output.json").write_text("[2]")
            with self.assertRaisesRegex(ValueError, "output does not match"):
                trace.measure(case)
