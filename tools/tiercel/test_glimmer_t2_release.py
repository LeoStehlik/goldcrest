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
