"""Boundary checks without models, networking or any service."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_t2_boundary as boundary


class BoundaryTests(unittest.TestCase):
    def test_one_based_runs(self):
        for n in (1, 255, 256, 257, 2048):
            with self.subTest(n=n):
                self.assertEqual(boundary.measure(list(range(22)) + [1000] * n),
                                 (n, 278 if n >= 256 else None))

    def test_first_run_is_not_necessarily_the_longest(self):
        ids = [12] + [4] * 258 + [7] + [4] * 310
        self.assertEqual(boundary.measure(ids), (310, 257))
        self.assertEqual(boundary.measure([1] * 255 + [2] + [1] * 255), (255, None))

    def test_matrix_has_a_control_for_each_experimental_setting(self):
        controls = list(boundary.matrix())
        self.assertEqual(len(controls), 34)
        self.assertEqual(len(set(controls)), 34)
        for name, chunk, draft, cache in controls:
            self.assertIn((name, 2048, True, 'off'), controls)
            if cache == 'return':
                self.assertIn((name, chunk, draft, 'save'), controls)
            if chunk != 2048 or not draft:
                self.assertEqual(cache, 'off')

    def test_filler_substitution_cannot_change_suffix(self):
        cases = []
        for i, word in enumerate(boundary.FILLERS):
            for size in boundary.SIZES:
                filler = ([1, 2] * size if word == 'varied' else [10 + i] * size)[:size - 2]
                cases.append(dict(name=f'{word}-{size}', ids=[3, *filler, 4], prefix=1, count=len(filler),
                                  expected='PINE BIRCH'))
        cases[-1]['ids'][-1] += 1
        data = json.dumps(dict(cases=cases, stock=[]))
        from unittest.mock import patch
        with patch.object(Path, 'read_text', return_value=data):
            with self.assertRaisesRegex(ValueError, 'suffix'):
                boundary.load(Path('fixture'))


if __name__ == '__main__':
    unittest.main()
