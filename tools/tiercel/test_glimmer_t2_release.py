"""Verify the relationship between the T2 archives without a GPU or weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_loop_check as check
import glimmer_t2_report as report


class ReleaseTests(unittest.TestCase):
    def test_calendar_tag_and_upstream_are_independent(self):
        source = "2" * 40
        record = dict(version=check.VERSION, tag="v" + check.VERSION,
                      upstream_base=check.UPSTREAM, source=source)
        self.assertEqual(check.check_release(record, "source"), source)
        for field, value in (("tag", check.UPSTREAM["version"]), ("version", "R5.3"),
                             ("upstream_base", {}), ("source", "f" * 12), ("source", "z" * 40)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.check_release({**record, field: value}, "source")

    def test_different_source_with_consistent_manifest_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("adapter.json", "adapter.safetensors", "README.md",
                         "LICENSE", "USAGE_POLICY.md", "LICENSE.basalt"):
                (root / name).touch()
            meta = dict(version=check.VERSION, tag=check.TAG, upstream_base=check.UPSTREAM,
                        code="a" * 40)
            (root / "ADAPTER.json").write_text(json.dumps(meta))
            sums = "".join(f"{check.sha(f)}  {f.name}\n" for f in root.iterdir())
            (root / "SHA256SUMS").write_text(sums)
            with self.assertRaisesRegex(ValueError, "source revisions differ"):
                check.check_adapter(root, "b" * 40)

    def test_ordered_builds_reuse_the_original_adapter(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for version in (check.FIRST_ORDER_VERSION, check.ORDER_VERSION, check.TEXT_VERSION):
                with self.subTest(version=version), patch.object(
                    check, "check_workers", return_value="b" * 40
                ) as workers:
                    (root / "BUILD.json").write_text(json.dumps({"version": version}))
                    self.assertEqual(check.verify_runtime(root), (True, check.ADAPTER_SOURCE))
                    workers.assert_called_once_with(root, ordered=True)
        for worker in (check.STOCK, check.LOOP):
            self.assertEqual(len({check.DIGESTS[worker], check.FIRST_ORDER_DIGESTS[worker],
                                  check.ORDER_DIGESTS[worker], check.TEXT_DIGESTS[worker]}), 4)
        self.assertEqual(set(check.ORDER_BUILDS),
                         {check.FIRST_ORDER_VERSION, check.ORDER_VERSION, check.TEXT_VERSION})

    def test_effective_order_matches_release_and_named_rollback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(report, "ROOT", root), patch.object(check, "check_workers", return_value="9" * 40):
                for version in (check.VERSION, *check.ORDER_BUILDS):
                    (root / "BUILD.json").write_text(json.dumps({"version": version}))
                    expected = "whole" if version == check.TEXT_VERSION else "auto"
                    other = "auto" if expected == "whole" else "whole"
                    cmd, _ = report.worker_args(Path("weights"), None)
                    self.assertNotIn("--attention-order", cmd)
                    self.assertEqual(report.verify_order("attention_order=" + expected, None), expected)
                    with self.assertRaisesRegex(ValueError, "wrong attention order"):
                        report.verify_order("attention_order=" + other, None)
                    legacy, _ = report.worker_args(Path("weights"), None, order="auto")
                    if version == check.VERSION:
                        self.assertNotIn("--attention-order", legacy)
                        self.assertEqual(report.verify_order("layers=52", "auto"), "auto")
                    else:
                        self.assertEqual(legacy[legacy.index("--attention-order") + 1], "auto")
                        self.assertEqual(report.verify_order("attention_order=auto", "auto"), "auto")
                    if version == check.TEXT_VERSION:
                        for requested in (None, "auto", "whole"):
                            with self.assertRaisesRegex(ValueError, "wrong attention order"):
                                report.verify_order("passes=2", requested)

    def test_candidate_uses_the_published_adapter_with_both_orders(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "BUILD.json").write_text(json.dumps({"version": check.ORDER_VERSION}))
            adapter = Path("sidecar")
            with patch.object(report, "ROOT", root), \
                    patch.object(check, "check_workers", return_value="9" * 40) as workers, \
                    patch.object(check, "check_adapter", return_value=adapter / "adapter.safetensors") as load, \
                    patch.object(check, "sha", return_value=check.ADAPTER):
                for order in ("auto", "whole"):
                    cmd, digest = report.worker_args(Path("weights"), adapter, order=order)
                    workers.assert_called_with(root, ordered=True)
                    load.assert_called_with(adapter, check.ADAPTER_SOURCE)
                    self.assertEqual(digest, check.ADAPTER)
                    self.assertEqual(cmd[cmd.index("--attention-order") + 1], order)
                with self.assertRaisesRegex(ValueError, "unsupported attention order"):
                    report.worker_args(Path("weights"), None, order="typo")
                (root / "BUILD.json").write_text(json.dumps({"version": check.VERSION}))
                with self.assertRaisesRegex(ValueError, "unsupported attention order"):
                    report.worker_args(Path("weights"), adapter, order="whole")
                workers.assert_called_with(root, ordered=False)

    def test_answer_client_binds_adapter_to_worker_revision(self):
        revision = "f" * 40
        with patch.object(check, "check_workers", return_value=revision), \
                patch.object(check, "check_adapter", return_value=Path("adapter.safetensors")) as load, \
                patch.object(check, "sha", return_value=check.ADAPTER):
            stock, digest = report.worker_args(Path("weights"), None)
            load.assert_not_called()
            self.assertIsNone(digest)
            self.assertNotIn("--loop-adapter", stock)
            self.assertEqual(Path(stock[0]).name, check.STOCK)
            loop, digest = report.worker_args(Path("weights"), Path("sidecar"))
            load.assert_called_once_with(Path("sidecar"), revision)
            self.assertEqual(digest, check.ADAPTER)
            self.assertIn("--loop-adapter", loop)
            self.assertEqual(Path(loop[0]).name, check.LOOP)
