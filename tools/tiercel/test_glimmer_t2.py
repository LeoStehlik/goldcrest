"""Guard the paired, single-question accounting of the isolated loop preview."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_t2_report as report
import glimmer_t2_answer as answer


def records():
    for seed in report.SEEDS:
        for mode in ('direct', 'xhigh'):
            if mode == 'xhigh' and seed == report.SEEDS[-1]:
                continue
            for arm in ('stock', 'local150'):
                for family in report.FAMILIES:
                    for idx in range(12):
                        name = f'{family}-{idx:02d}'
                        text = f'{name}_{seed}_{mode}'.encode()
                        digest = hashlib.sha256(text).hexdigest()
                        right = (arm == 'local150') == (idx != 2)
                        yield dict(**report.direct_stop('eos', 48 if mode == 'direct' else 4096, 3),
                                   name=name, seed=seed, mode=mode, arm=arm, prompt_sha256=digest,
                                   prompt=(1300 if idx < 4 else 1620) + 3 * (mode == 'direct'),
                                   expected='1', answer='1' if right else '2', sha256='42' * 32,
                                   tokens=3, finish='eos', accepted=2, offered=9, reused=0,
                                   prompt_ms=2500, decode_ms=90, wall_s=2.6)


class SystemMeasurements(unittest.TestCase):
    def test_recorded_controls(self):
        data = json.loads(report.DATA.with_name('systems.json').read_text())
        result = report.systems(data)
        self.assertEqual(result['stock'][0], 2476)
        self.assertEqual(result['local150'][0], 2427)

    def test_independent_gates(self):
        for label, field, changed in [('cold', 'positions_correct', 5), ('return', 'reused', 100087),
                                      ('review-grouping', 'sha256', '00' * 32),
                                      ('py-gaps', 'matches_original', False)]:
            data = json.loads(report.DATA.with_name('systems.json').read_text())
            request = next(r for r in data['runs']['local1501']['requests'] if r['label'] == label)
            request[field] = changed
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.systems(data)


class T2Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / 'ledger.jsonl'
        self.rows = list(records())

    def check(self, rows):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return report.read(self.path)

    def test_paired(self):
        # 66 gains and six new losses, a different count from the net gain of 60.
        data = self.check(reversed(self.rows))
        a, b = [data[report.SEEDS[0], 'direct', arm] for arm in ('stock', 'local150')]
        with contextlib.redirect_stdout(io.StringIO()):
            x, y, wins, losses = report.comparison('paired', a, b)
            report.report(data)
        self.assertEqual((x[:2], y[:2], len(wins), len(losses)), ((6, 216), (66, 216), 66, 6))

    def test_generator_savings_can_be_offset_by_prefill(self):
        slow = dict(prompt=1600, expected='5', wall_s=4.5, prompt_ms=2000, decode_ms=2450)
        fast = dict(prompt=1603, expected='5', wall_s=3.1, prompt_ms=3000, decode_ms=80)
        delta = report.timing_breakdown({'a': slow}, {'a': fast})
        for key, value in dict(wall=1.4, prefill=-1.0, generation=2.37, other=0.03).items():
            self.assertAlmostEqual(delta[key], value)
        with self.assertRaisesRegex(ValueError, 'answer key'):
            report.timing_breakdown({'a': slow}, {'a': dict(fast, expected='4')})

    def test_preserve_timeout(self):
        self.rows[2].update(finish='length', tokens=48, **report.direct_stop('length', 48, 48))
        data = self.check(self.rows)
        item = data[report.SEEDS[0], 'direct', 'stock']['revision-02']
        self.assertEqual(item['answer'], item['expected'])
        self.assertFalse(item['right'])
        self.assertEqual(item['termination_cause'], 'output_budget')

    def test_finish_flag_does_not_override_evidence(self):
        self.rows[2]['termination_cause'] = 'output_budget'
        with self.assertRaisesRegex(ValueError, 'termination evidence'):
            self.check(self.rows)

    def test_missing_and_duplicate(self):
        for rows in (self.rows[:-1], self.rows[:-72], self.rows[:288], self.rows + self.rows[:1]):
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                self.check(rows)

    def test_pair_identity(self):
        for patch in (dict(expected='3'), dict(prompt=1401), dict(prompt_sha256='01' * 32)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check([dict(self.rows[0], **patch), *self.rows[1:]])

    def test_malformed_timings(self):
        for patch in (dict(wall_s=float('nan')), dict(decode_ms=-1), dict(accepted=12),
                      dict(tokens=True), dict(tokens=49), dict(reused=1), dict(sha256='42')):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check([dict(self.rows[0], **patch), *self.rows[1:]])


class ReaderTests(unittest.TestCase):
    def test_self_contained_question(self):
        messages, tools = answer.request('{"messages":[{"role":"user","content":"Which rack?"}]}')
        self.assertEqual(messages[0]['content'], 'Which rack?')
        self.assertIsNone(tools)

    def test_prior_tool_result(self):
        data = dict(messages=[dict(role='user', content='Which rack?'),
                              dict(role='tool', name='read', content='S9')], tools=[])
        self.assertEqual(answer.request(json.dumps(data)), (data['messages'], []))

    def test_chat_history_normalizes_tools(self):
        args = {'rack': '007', 'optional': None, 'code': '123'}
        for representation in (args, json.dumps(args)):
            with self.subTest(representation=type(representation).__name__):
                fn = dict(name='read', arguments=representation)
                turns = [dict(role='user', content='Where?'),
                         dict(role='assistant', content=None, tool_calls=[dict(id='c1', function=fn)]),
                         dict(role='tool', tool_call_id='c1', content='LIME')]
                definitions = [dict(type='function', function=dict(name='read', parameters={'type': 'object'}))]
                request = json.dumps(dict(messages=turns, tools=definitions))
                messages, tools = answer.history(*answer.request(request))
                self.assertEqual(messages[1]['tool_calls'][0]['function']['arguments'], args)
                self.assertEqual(messages[-1]['name'], 'read')
                self.assertEqual(tools[0]['name'], 'read')

    def test_no_null_user_or_empty_assistant(self):
        for role in ('assistant', 'user'):
            turns = [dict(role=role, content=None), dict(role='user', content='OK?')]
            with self.subTest(role=role), self.assertRaises(ValueError):
                answer.request(json.dumps(dict(messages=turns)))

    def test_require_text_and_no_implicit_settings(self):
        for data in ({}, {'messages': []}, {'messages': [{'role': 'user', 'content': ['picture']}]},
                     {'messages': [{'role': 'assistant', 'content': 'already answered'}]},
                     {'messages': [{'role': 'user', 'content': 'Which rack?'}], 'temperature': 1}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                answer.request(json.dumps(data))


if __name__ == '__main__':
    unittest.main()
