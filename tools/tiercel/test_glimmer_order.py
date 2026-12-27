"""The offline gate must reject mistakes in the measured path as well as output drift."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_loop_check as release
import glimmer_order_check as order


class Comparison(unittest.TestCase):
    def setUp(self):
        self.control = {
            "label": "control",
            "prompt": 787,
            "fresh": 787,
            "reused": 0,
            "prompt_sha256": "ABC",
            "tokens": 8,
            "sha256": "DEF",
            "finish": "length",
        }
        self.test = dict(self.control, label="warm", fresh=17, reused=770)

    def test_artifact_version_is_explicit(self):
        record = {
            "version": release.ORDER_VERSION,
            "tag": "v" + release.ORDER_VERSION,
            "upstream_base": release.UPSTREAM,
            "source": "a" * 40,
        }
        self.assertEqual(
            release.check_release(record, "source", version=release.ORDER_VERSION), record["source"]
        )
        with self.assertRaises(ValueError):
            release.check_release(record, "source")
        record["tag"] = release.TAG
        with self.assertRaises(ValueError):
            release.check_release(record, "source", version=release.ORDER_VERSION)
        self.assertEqual(set(release.ORDER_DIGESTS), set(release.DIGESTS))
        self.assertTrue(set(release.ORDER_DIGESTS.values()).isdisjoint(release.DIGESTS.values()))

    def test_pinned_input(self):
        data = order.fixtures()
        self.assertEqual(
            {key: len(ids) for key, ids in data.items()},
            {"ledger": 1617, "review": 258, "suffix": 16},
        )

    def test_matching_wrong_outputs_are_insufficient(self):
        with self.assertRaises(RuntimeError):
            order.check_ledger(dict(self.test, tokens=2, finish="eos"))

    def test_accepts_exact_result(self):
        order.compare(self.control, self.test, 770)

    def test_rejects_cold_fallback_and_wrong_inputs(self):
        for delta in [
            {"reused": 0, "fresh": 787},
            {"fresh": 18},
            {"prompt_sha256": "changed"},
            {"prompt": 786},
            {"tokens": 7},
            {"finish": "eos"},
            {"sha256": "changed"},
        ]:
            with self.subTest(**delta), self.assertRaises(RuntimeError):
                order.compare(self.control, dict(self.test, **delta), 770)

    def test_default_control_collects_all_failures(self):
        report = {}
        order.record_pair(report, self.control, dict(self.test, sha256="wrong"), 770)
        order.record_pair(report, self.control, self.test, 0)
        order.record_pair(report, self.control, self.test, 770)
        self.assertEqual(len(report["failures"]), 2)
        self.assertIn("sha256", report["failures"][0])
        self.assertIn("split", report["failures"][1])
        self.assertEqual(report["pairs"], [["control", "warm"]] * 3)

    def test_reference_must_be_uncached(self):
        with self.assertRaises(RuntimeError):
            order.compare(self.test, self.test, 770)


if __name__ == "__main__":
    unittest.main()
