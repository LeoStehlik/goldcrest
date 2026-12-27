#!/usr/bin/env python3
"""Verify the stored HTTP pairs. Does not launch a server, load weights or run generated programs."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

ARMS = ('stock', 'local150')
EDGE = (1023, 1024, 1279, 1280, 1281, 2047, 2048, 2049)


def check(valid, note):
    if not valid:
        raise ValueError(note)


def key(values, field='name'):
    result = {r[field]: r for r in values}
    check(len(result) == len(values), 'duplicated row')
    return result


def reasoning_budget(cap):
    if cap < 1024:
        return None
    return cap - min(max(512, cap // 4), cap // 2)


def grade(value, code, cap):
    check(value['finish'] in ('eos', 'length'), 'unknown finish')
    check(0 < value['output_tokens'] <= cap and value['prompt_tokens'] > 0, 'bad token count')
    check(math.isfinite(value['wall_s']) and value['wall_s'] > 0, 'bad wall clock')
    check(type(value['pass_all']) is bool, 'missing grade')
    check(value['finish'] == 'eos' or not value['pass_all'], 'capped answer treated as success')
    if code and 'primary' in value:
        for field in ('primary', 'extra'):
            hit, total = value[field]
            check(0 <= hit <= total and total > 0, 'invalid test result')
            check((hit == total and value['finish'] == 'eos') == value['pass_all'], 'fixture mismatch')


def outcomes(items):
    check(Counter(x['kind'] for x in items.values()) == {'hard': 8, 'fresh': 14}, 'program and question counts')
    for item in items.values():
        code = item['kind'] == 'fresh'
        cap = item['cap']
        check(cap == (2048 if code else 1280), 'changed limits')
        for src in ('worker', 'server'):
            grade(item[src], code, cap)
        check(item['worker']['prompt_tokens'] == item['server']['prompt_tokens'], 'prompt count')
        if 'disabled' in item:
            grade(item['disabled'], code, cap)
            for k in ('output_hash', 'finish', 'pass_all', 'output_tokens', 'prompt_tokens'):
                check(item['worker'][k] == item['disabled'][k], f'control disagreement in {k}')
    for src in ('worker', 'server'):
        for field, expected in (('primary', 281), ('extra', 896)):
            check(sum(r[src][field][1] for r in items.values() if r['kind'] == 'fresh') == expected,
                  'fixture denominator')
    for kind in ('fresh', 'hard'):
        rows = [r for r in items.values() if r['kind'] == kind]
        for src in ('worker', 'server'):
            print(kind, src, f"{sum(x[src]['pass_all'] for x in rows)}/{len(rows)}",
                  f"{sum(x[src]['wall_s'] for x in rows):.2f}s")


def controls(items, pairs):
    check(len(items) == 6 and items.keys() == {k for k, r in pairs.items() if 'disabled' in r}, 'control set')
    for n, r in items.items():
        ref = pairs[n]
        check(r['cap'] == ref['cap'] and r['threshold'] == reasoning_budget(r['cap']), 'wrong threshold')
        check(r['in_equal'] and r['direct_equals_off'] and r['plain_sha256'] == ref['raw_sha256'], 'worker hash')
        check(r['raw_non_reserved_size'] == ref['worker']['output_tokens'], 'off count')
        check(r['on_api_count'] == ref['server']['output_tokens'], 'server count')
        check(r['off_pass'] == ref['disabled']['pass_all'] and r['on_pass'] == ref['server']['pass_all'], 'verdict')
        if r['header_tokens']:
            used = r['consumed_before_header']
            check(used - r['threshold'] == r['observed_boundary_delta'], 'cutoff')
            check(r['next_in'] == r['prompt_n'] + used + r['header_tokens'], 'continuation input length')
            check(r['first_leg_n'] == used + r['unconsumed'], 'discarded output')
            check(r['logical_size'] == used + r['header_tokens'] + r['second_out'], 'effective output')
            check(r['allowance_left'] == r['cap'] - used - r['header_tokens'], 'remaining allowance')
            check(r['first_different'] == 1 + r['common_prefix'], 'index base')
            check(r['common_prefix'] >= used and r['raw_shared'] >= used, 'early divergence')
    print('Off matches direct', len(items), 'Recovered', sum(r['on_pass'] and not r['off_pass'] for r in items.values()))



def traffic(items):
    ledgers = [r for r in items.values() if r['suite'] == 'ledger']
    boundaries = [r for r in items.values() if r['suite'] == 'boundary']
    check(len(ledgers) == 72 and len(items) == 78, 'wire record count')
    check(sorted(r['n'] for r in boundaries) == [1535, 1536, 1537, 2047, 2048, 2049], 'input boundary cases')
    for r in items.values():
        check(r['cap'] == r['ask'] == 2048, 'first request generation allowance')
        check(r['n'] == r['http_in'] and r['prompt'] == r['day_input'] == r['replay_in'], 'prompt identity')
        check(0 < r['http_n'] <= r['cap'] and 0 < r['replay_n'] <= r['cap'], 'generation limits')
        check(r['reused'] == 0, 'direct replay reused input')
        if r['suite'] == 'ledger':
            check(r['archived'] != r['immediate'] and r['prompt'] != r['immediate'], 'forced answer')
            check(r['archived'] == r['lower_cap_input'], 'changed input in budget control')
            check(r['changes'] == 1 and r['shared'] == 39, 'unexpected calendar change')
            check(r['day_immediate_prompt_n'] == r['n'] + 3, 'answer header')
    print('Input boundaries checked', len(boundaries))
    print('Ledger HTTP', sum(r['correct'] for r in ledgers), 'of', len(ledgers),
          'Matching direct outputs', sum(r['http_out'] == r['replay_out'] for r in ledgers))
    print('Same generation at both output caps',
          sum(r['lower_cap_output'] == r['original_output'] for r in ledgers))
    print('Same generation at both dates', sum(r['lower_cap_output'] == r['replay_out'] for r in ledgers))
    print('Immediate, same date as HTTP', sum(r['day_immediate_right'] for r in ledgers))


def sweep(items):
    samples = key([v for k, v in items.items() if k.startswith('fifo-')], 'cap')
    check(sorted(samples) == list(EDGE), 'sweep cases')
    check(len({x['input_hash'] for x in samples.values()}) == 1, 'switched prompt')
    for cap, r in samples.items():
        check(reasoning_budget(cap) == r['budget'], 'wrong reasoning allowance')
        check(0 < r['count'] <= cap, 'sweep output limit')
        if r['changed_header']:
            check(r['budget'] is not None, 'injection below threshold')
            check(r['consumed'] == r['budget'] + r['offset'], 'header position')
            check(r['attempt_matches_off_through'] >= r['consumed'], 'prior mismatch')
            check(r['first_change'] == r['attempt_matches_off_through'] + 1, 'token position')
    print('First different token (one-based)', [(k, v['first_change']) for k, v in samples.items()])


def ordinary(records, controls):
    seen = set()
    for r in records:
        pair = r['mode'], r['name']
        check(pair not in seen and r['name'] in controls, 'unexpected or duplicate cached run')
        seen.add(pair)
        check(r['nlegs'] in (1, 2), 'unexpected number of requests')
        check(r['prompt'] == r['first_reused'] + r['first_fresh'], 'first leg accounting')
        if r['nlegs'] == 2:
            check(r['second_n'] == r['second_reused'] + r['second_fresh'], 'second leg accounting')
        check(r['fresh'] == r['first_fresh'] + r.get('second_fresh', 0), 'total prefill')
        ref = controls[r['name']]
        check(r['same_tokens'] == (r['output_hash'] == ref['logical_sha256']), 'generated token check')
        if r['mode'] == 'stream':
            check(0 < r['first_content_s'] <= r['wall_s'], 'streaming time')
    expected = {('ordinary', k) for k in controls} | {('stream', 'review-fifo'), ('stream', 'py-path')}
    check(seen == expected, 'missing cache comparison')
    print('Default cache and stream controls', len(seen), 'Visible matches', sum(r['same_visible'] for r in records))


def trace_end(record):
    api = record['api_finish_reason']
    worker = record['worker_finish']
    limit, n = record['output_limit'], record['output_count']
    check(type(n) is int and type(limit) is int and 0 < n <= limit, 'generation count')
    check(record['at_output_limit'] is (n == limit), 'cap flag')
    check(api in (None, 'length', 'stop'), 'unexpected API label')
    if worker is None:
        check(record['trial'].startswith('api-original') and api is not None, 'missing worker receipt')
        check(record['worker_limit'] is None and record['worker_count'] is None, 'invented worker counts')
        return 'unknown', 'api_only'
    check(worker in ('eos', 'length', 'stop'), 'unknown worker status')
    check(0 < record['worker_count'] <= record['worker_limit'], 'worker output count')
    if api is None:
        check('legs' not in record and n == record['worker_count'] and limit == record['worker_limit'],
              'invalid direct worker limits')
    else:
        legs = record['legs']
        check(len(legs) == (2 if record['intervention'] else 1), 'additional worker request')
        check(legs[0]['prompt_sha256'] == record['input_hash'] and legs[0]['prompt'] == record['input_count'],
              'input hashes or count')
        check(legs[0]['limit'] == limit, 'changed first allowance')
        for i, leg in enumerate(legs, start=1):
            check(leg['leg'] == i and leg['prompt'] == leg['fresh'] + leg['reused'], 'leg or cache accounting')
            check(0 < leg['worker_tokens'] <= leg['limit'], 'worker count')
        last = legs[-1]
        check((last['worker_finish'], last['limit'], last['worker_tokens']) ==
              (worker, record['worker_limit'], record['worker_count']), 'last leg does not match')
        if len(legs) == 2:
            check(record['intervention'] == 'answer_room' and
                  record['reasoning_spent_on_wrap'] == reasoning_budget(limit), 'wrap evidence')
            delta = last['prompt'] - legs[0]['prompt']
            check(delta + last['limit'] == limit and delta + last['worker_tokens'] == n,
                  'continuation budget accounting')
        else:
            check(record['reasoning_spent_on_wrap'] is None, 'unexpected wrap')
    if record['repeat_stop_tokens'] is not None:
        check(api == 'length' and worker == 'stop' and record['repeat_stop_tokens'] == 256 and
              256 <= n <= record['worker_count'], 'repetition guard evidence')
        return 'repetition_guard', 'server_repeat_stop'
    if worker == 'length':
        check(api in (None, 'length') and n == limit and record['worker_limit'] == record['worker_count'],
              'unconfirmed exhaustion')
        return 'output_budget', 'worker_and_request_at_limit'
    check(worker == 'eos' and api in (None, 'stop'), 'unattributed cancellation')
    return 'end_of_sequence', 'worker_eos'


def termination_records(blocks, rows):
    counts = Counter(r['trial'] for r in rows)
    check(counts == {'http': 168, 'http-disabled': 12, 'sweep': 17, 'sweep-disabled': 3,
                     'cache-default': 12, 'stream': 4, 'filler': 7, 'api-original': 44,
                     'api-original-disabled': 12, 'direct-original': 44, 'direct-replay': 156,
                     'immediate-replay': 144, 'fixed-date': 144}, 'termination denominator')
    by_case = {(r['arm'], r['trial'], r['name']): r for r in rows}
    check(len(by_case) == len(rows) and all(t[0] in ARMS for t in by_case), 'invalid case identifier')
    for r in rows:
        expect = trace_end(r)
        check((r['termination_cause'], r['termination_evidence']) == expect, 'stop attribution')
    for arm, tables in blocks.items():
        for name, pair in tables['outcomes'].items():
            for kind, trial in [('worker', 'direct-original'), ('server', 'api-original'),
                                ('disabled', 'api-original-disabled')]:
                if kind not in pair:
                    continue
                q = by_case[arm, trial, name]
                check(pair['cap'] == q['output_limit'] and q['output_count'] == pair[kind]['output_tokens'],
                      'scored request allowance')
                if kind == 'worker':
                    check(q['generation_hash'] == pair['raw_sha256'] and q['input_hash'] == pair['prompt_sha256'],
                          'scored worker mismatch')
                else:
                    check(q['user_hash'] == pair['user_sha256'] and q['termination_cause'] == 'unknown',
                          'historical request mismatch')
        for name, row in tables['controls'].items():
            a = by_case[arm, 'http', name]
            b = by_case[arm, 'http-disabled', name]
            check(a['input_hash'] == b['input_hash'] == tables['outcomes'][name]['prompt_sha256'],
                  'control prompt link')
            check(b['legs'][0]['sha256'] == row['plain_sha256'] and a['output_count'] == row['logical_size'],
                  'control output link')
        for name, pair in tables['wire'].items():
            a = by_case[arm, 'http', name]
            b = by_case[arm, 'direct-replay', name]
            check(pair['prompt'] == a['input_hash'] == b['input_hash'] and
                  pair['http_out'] == a['legs'][0]['sha256'] and pair['replay_out'] == b['generation_hash'],
                  'worker replay link')
            check(a['api_finish_reason'] == pair['http_finish'] and b['worker_finish'] == pair['replay_finish'],
                  'API or worker status changed')
            if pair['suite'] == 'ledger':
                for trial, prompt, output in [('immediate-replay', 'day_immediate', 'day_immediate_out'),
                                              ('fixed-date', 'lower_cap_input', 'lower_cap_output')]:
                    r = by_case[arm, trial, name]
                    check(r['input_hash'] == pair[prompt] and r['generation_hash'] == pair[output], 'date replay')
        for name, row in tables['filler'].items():
            r = by_case[arm, 'filler', name]
            check(r['input_hash'] == row['prompt_sha256'] and r['output_count'] == row['api_output_tokens'] and
                  r['input_count'] == row['prompt'] == int(name.split('-')[-1]) and
                  r['output_limit'] == row['cap'] == 2048 and r['api_finish_reason'] == row['finish'] and
                  r['legs'][0]['worker_tokens'] == row['first_generated'] and len(r['legs']) == row['nlegs'] and
                  r['legs'][0]['sha256'] == row['first_digest'], 'filler replay')
        for name, row in tables['edge'].items():
            r = by_case[arm, 'sweep', name]
            check(r['input_hash'] == row['input_hash'] and r['output_count'] == row['count'] and
                  r['output_limit'] == row['cap'] and r['api_finish_reason'] == row['finish'] and
                  (r['intervention'] == 'answer_room') == row['changed_header'], 'output sweep link')
    print('Termination causes', dict(Counter(r['termination_cause'] for r in rows)))
    print('HTTP length labels', dict(Counter(r['termination_cause'] for r in rows if r['api_finish_reason'] == 'length')))



def verify(data):
    check(set(data) == {'outcomes', 'controls', 'wire', 'edge', 'ordinary', 'filler'}, 'unexpected trial')
    check(all(set(x['arm'] for x in v) == set(ARMS) for v in data.values()), 'unknown or missing worker')
    blocks = {}
    for arm in ARMS:
        print(arm)
        d = {k: key([r for r in block if r['arm'] == arm]) for k, block in data.items() if k != 'ordinary'}
        outcomes(d['outcomes'])
        controls(d['controls'], d['outcomes'])
        ordinary([r for r in data['ordinary'] if r['arm'] == arm], d['controls'])
        traffic(d['wire'])
        sweep(d['edge'])
        for length in (2047, 2048, 2049):
            probe = d['filler'][f'varied-{length}']
            check(probe['prompt'] == length and probe['cap'] == 2048 and probe['longest_prompt'] <= 2,
                  'length control')
        print('Varied filler', sum(r['correct'] for k, r in d['filler'].items() if k.startswith('varied-')), 'of 3')
        blocks[arm] = d
    source = Path(__file__).with_name('termination.jsonl')
    termination_records(blocks, [json.loads(line) for line in source.read_text().splitlines()])
    diag = blocks['stock']['filler']['boundary-2048']
    first = blocks['stock']['wire']['boundary-2048']
    check(diag['prompt_sha256'] == first['prompt'] and first['http_n'] < first['cap'], 'changed repetition control')
    check(diag['direct_generated'] == first['replay_n'] and diag['direct_finish'] == first['replay_finish']
          and diag['direct_correct'] == first['replay_right'], 'direct repetition replay')
    check(diag['run_at_original_stop'] == 256 and diag['prior_to_stop'] == 255, 'repeat counter')
    check(diag['original_worker_prefix'] and diag['repeat_worker_prefix'], 'unexplained cutoff')
    for part, field in (('outcomes', 'prompt_sha256'), ('wire', 'prompt')):
        a, b = [blocks[t][part] for t in ARMS]
        check(a.keys() == b.keys(), 'different questions')
        check(all(a[n][field] == b[n][field] for n in a), 'prompt variation between arms')


if __name__ == '__main__':
    source = Path(__file__).with_name('serving.json')
    try:
        verify(json.loads(source.read_text()))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f'Incomplete serving evidence. {exc}')
