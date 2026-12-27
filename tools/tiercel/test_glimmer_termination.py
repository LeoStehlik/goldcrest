"""Regression checks for server/worker disagreement, without a model or network."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_http_check as api
from glimmer_termination import direct, termination


class FinishTests(unittest.TestCase):
    def test_limit_fields_after_server_validation(self):
        for value, expected in [(None, 1536), (0, 1536), ('1024', 1024), (-1, None), (64.0, 64)]:
            data = dict(max_tokens=1536, max_completion_tokens=value)
            self.assertEqual(api.requested_limit('/v1/chat/completions', data), expected)
            self.assertEqual(api.requested_limit('/v1/messages', data), 1536)
        for value in (None, '0', '-1'):
            self.assertIsNone(api.requested_limit('/v1/chat/completions', {'max_tokens': value}))

    def test_sent_cancel_needs_an_acknowledgement(self):
        record = dict(requested=90, produced=1, explicit_cancel=True)
        self.assertEqual(termination(**record)['termination_cause'], 'unknown')
        self.assertEqual(termination(**record, worker_reason='eos')['termination_cause'], 'end_of_sequence')
        self.assertEqual(termination(**record, worker_reason='error')['termination_cause'], 'worker_error')

    def test_api_alone(self):
        for count in (278, 2048, None):
            with self.subTest(count=count):
                row = termination(requested=2048, produced=count, api_reason='length')
                self.assertEqual(row['api_finish_reason'], 'length')
                self.assertIsNone(row['worker_finish'])
                self.assertEqual(row['termination_cause'], 'unknown')
                self.assertEqual(row['termination_evidence'], 'api_only')

    def test_real_client_records_limit_and_raw_reason(self):
        c = api.Client(1, 'test')
        result = dict(choices=[dict(message=dict(content=''), finish_reason='length')],
                      usage=dict(prompt_tokens=2048, completion_tokens=278))
        response = io.BytesIO(json.dumps(result).encode())
        with patch.object(c, 'open', return_value=response), contextlib.redirect_stdout(io.StringIO()):
            _, _, r = c.send('repeat', [dict(role='user', content='test')], max_tokens=2048)
        self.assertEqual(r['finish'], r['api_finish_reason'])
        self.assertFalse(r['at_output_limit'])
        self.assertEqual(r['termination_cause'], 'unknown')
        self.assertEqual(r['output_limit'], 2048)
        self.assertEqual(r['output_count'], 278)

    def test_guard_with_inflight_tokens(self):
        obs = termination(requested=2048, produced=278, api_reason='length', worker_reason='stop',
                          worker_limit=2048, worker_count=288, repetition_guard=256)
        self.assertEqual(obs['api_finish_reason'], 'length')
        self.assertEqual(obs['worker_finish'], 'stop')
        self.assertEqual(obs['termination_cause'], 'repetition_guard')
        self.assertEqual(obs['repeat_stop_tokens'], 256)
        self.assertFalse(obs['at_output_limit'])

    def test_guard_does_not_follow_from_worker_cancellation(self):
        obs = termination(requested=2048, produced=278, api_reason='length', worker_reason='stop',
                          worker_limit=2048, worker_count=288)
        self.assertEqual(obs['termination_cause'], 'unknown')

    def test_one_token_less_is_unknown(self):
        self.assertEqual(direct('length', 2048, 2047)['termination_cause'], 'unknown')
        self.assertEqual(direct('length', 2048, 2048)['termination_cause'], 'output_budget')
        self.assertEqual(direct('eos', 2048, 2048)['termination_cause'], 'end_of_sequence')

    def test_wrap_is_separate_from_request_end(self):
        for finish, count, reason in [('stop', 76, 'eos'), ('length', 504, 'length')]:
            obs = termination(requested=2048, produced=1544 + count, api_reason=finish, worker_reason=reason,
                              worker_limit=504, worker_count=count, intervention='answer_room')
            self.assertEqual(obs['intervention'], 'answer_room')
            self.assertEqual(obs['termination_cause'], 'output_budget' if count == 504 else 'end_of_sequence')

    def test_diagnostics_need_distinct_evidence(self):
        with self.assertRaises(ValueError):
            termination(requested=300, produced=280, repetition_guard=256, explicit_cancel=True)
        with self.assertRaises(ValueError):
            termination(requested=300, produced=120, repetition_guard=256)
        with self.assertRaises(ValueError):
            direct('length', 17, 18)
        with self.assertRaises(ValueError):
            direct('length', True, 1)
        self.assertEqual(termination(requested=90, produced=1, explicit_cancel=True,
                                     worker_reason='stop')['termination_cause'], 'cancelled')


if __name__ == '__main__':
    unittest.main()
