#!/usr/bin/env python3
"""Check or replay the stock worker input-length experiment on twelve synthetic prompts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'tiercel'))
from glimmer_t2_report import require, verify_order, worker_args
from glimmer_termination import direct

DOCS = ROOT / 'docs/glimmer-t2'
SIZES = (2047, 2048, 2049)
FILLERS = ('boundary', 'varied', 'hill', 'leaf')


def digest(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids)).hexdigest()


def measure(ids):
    """Report the first 256-run position counting from one, without revealing any generated token."""
    peak = position = 0
    first = None
    for _, run in groupby(ids):
        length = sum(1 for _ in run)
        if length >= 256 and first is None:
            first = position + 256
        peak = max(peak, length)
        position += length
    return peak, first


def matrix():
    for kind in FILLERS:
        for n in SIZES:
            key = f'{kind}-{n}'
            yield key, 2048, True, 'off'
            if kind in ('boundary', 'varied'):
                yield key, 1536, True, 'off'
                yield key, 1024, True, 'off'
                yield key, 2048, False, 'off'
                if n == 2048:
                    yield key, 2048, True, 'save'
                    yield key, 2048, True, 'return'


def load(path):
    raw = json.loads(path.read_text())
    cases = {r['name']: r for r in raw['cases']}
    require(len(raw['cases']) == len(cases) == 12, 'fixture count')
    prefixes, ends, variants = set(), set(), set()
    for word in FILLERS:
        prior = []
        for n in SIZES:
            r = cases[f'{word}-{n}']
            seq, pre, count = r['ids'], r['prefix'], r['count']
            require(r['expected'] == 'PINE BIRCH' and len(seq) == n, 'question or length')
            require(all(type(x) is int and 0 <= x < 202048 for x in seq), 'invalid input ID')
            require(0 < pre < pre + count < n and count > 1800, 'filler range')
            prefixes.add(tuple(seq[:pre]))
            ends.add(tuple(seq[pre + count:]))
            filler = seq[pre:pre + count]
            require(filler[:len(prior)] == prior, 'unexpected edit within filler')
            peak, _ = measure(filler)
            require(peak <= 2 if word == 'varied' else peak == count, 'filler kind')
            prior = filler
        variants.add(tuple(prior))
    require(len(prefixes) == len(ends) == 1 and len(variants) == 4, 'fixed suffix or padding')
    index = {(r['name'], r['chunk'], r['draft'], r['cache']): r for r in raw['stock']}
    require(set(index) == set(matrix()) and len(index) == len(raw['stock']), 'control matrix')
    observed = [json.loads(line) for line in (DOCS / 'termination.jsonl').read_text().splitlines()]
    api = {r['name']: r for r in observed if r['arm'] == 'stock' and
           (r['trial'] == 'http' or (r['trial'] == 'filler' and r['name'].startswith('varied-')))}
    for (name, chunk, draft, cache), row in index.items():
        ids = cases[name]['ids']
        require(row['prompt'] == len(ids) == row['fresh'] + row['reused'], 'prompt count')
        require(row['reused'] == 0 or cache == 'return', 'unexpected reuse')
        require(row['prompt_sha256'] == digest(ids), 'input digest')
        require(draft or row['accepted'] == row['offered'] == 0, 'drafting still active')
        require(row['finish'] in ('eos', 'length') and 0 < row['tokens'] <= 2048, 'worker status')
        stop = direct(row['finish'], 2048, row['tokens'])
        required = ('termination_cause', 'termination_evidence', 'worker_finish', 'api_finish_reason',
                    'output_limit', 'output_count', 'at_output_limit')
        require(all(k in row and row[k] == stop[k] for k in required), 'termination evidence')
        require(stop['termination_cause'] in ('end_of_sequence', 'output_budget'), 'incomplete worker exit')
        require(0 < row['longest_run'] <= row['tokens'], 'run length')
        require((row['first_256'] is None) == (row['longest_run'] < 256), 'run threshold')
        if row['first_256'] is not None:
            require(256 <= row['first_256'] <= row['tokens'], 'run position')
        require((row['delta'] is None) == (row['sha256'] == index[name, 2048, True, 'off']['sha256']),
                'first divergent position')
        if name in api:
            seen = api[name]
            leg = seen['legs'][0]
            require(row['prompt_sha256'] == seen['input_hash'] and row['pipe'] == leg['sha256'] and
                    row['pipe_count'] == leg['worker_tokens'], 'HTTP receipt')
            if seen['termination_cause'] == 'repetition_guard' and row['compared_pipe']:
                require(row['first_256'] == seen['output_count'], 'guard count')
    return cases, index


def replay(args, cases, index):
    from glimmer_check import Worker, g
    from glimmer_a4_check import visible
    weights = args.weights.resolve()
    command, _ = worker_args(weights, None, order=args.attention_order)
    command[command.index('--chunk') + 1] = str(args.chunk)
    tokeniser = g.tokenizer(weights / 'INT4')
    info, changed = {'runs': []}, []
    selected = [k for k in index if k[1:] == (args.chunk, not args.target_only, 'off')
                and (args.case is None or k[0] == args.case)]
    require(bool(selected), 'no recorded combination with those settings')
    with args.out.open('x') as out, Worker(command, info) as worker:
        order = verify_order(info['info'], args.attention_order)
        for key in selected:
            worker.send('CLEAR')
            require(worker.line() == 'CLEARED', 'cache clear')
            name = key[0]
            ids = cases[name]['ids']
            tokens, hit = worker.run(name, ids, 2048, 'cache_prompt=0 ckpt=0 temperature=0 dflash2=' + str(int(key[2])))
            r = info['runs'][-1]
            require(not hit and r['prompt_sha256'] == digest(ids), 'input changed')
            peak, first = measure(tokens)
            ok = r['finish'] == 'eos' and visible(tokeniser, tokens, True, r['finish']).strip() == cases[name]['expected']
            ref = index[key]
            matches = (ok == ref['answered'] and (peak, first) == (ref['longest_run'], ref['first_256'])
                       and all(r[k] == ref[k] for k in ('tokens', 'finish', 'sha256')))
            if not matches:
                changed.append(name)
            item = dict(r, longest_run=peak, first_256=first, answered=ok, matches=matches,
                        chunk=args.chunk, draft=key[2], attention_order=order)
            item.update(direct(r['finish'], 2048, len(tokens)))
            print(json.dumps(item, sort_keys=True), file=out, flush=True)
    require(not changed, 'changed results in ' + ', '.join(changed))
    print(f'{len(selected)} direct worker generations matched.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='root of INT4 and INT4-assistant')
    parser.add_argument('--attention-order', choices=('auto', 'whole'),
                        help='override the worker default for live runs against the original boundary cases')
    parser.add_argument('--out', type=Path, help='start a stock worker and write to a new file')
    parser.add_argument('--chunk', type=int, default=2048, choices=(1024, 1536, 2048))
    parser.add_argument('--case', help='choose one prompt, e.g. boundary-2048')
    parser.add_argument('--target-only', action='store_true', help='turn drafting off for the generation')
    args = parser.parse_args()
    if args.attention_order and not args.out:
        parser.error('--attention-order needs --out')
    if bool(args.out) != bool(args.weights) or (not args.out and (args.case or args.target_only or args.chunk != 2048)):
        parser.error('use --weights and --out together to replay')
    cases, index = load(DOCS / 'boundary.json')
    print(f'{len(cases)} synthetic prompts. Same prefix, suffix and expected answer. {len(index)} stock controls.')
    print('Direct stop causes', dict(Counter(r['termination_cause'] for r in index.values())))
    print('Direct generations reaching 256 consecutive equal IDs',
          [(n, c, d, k) for (n, c, d, k), r in index.items() if r['first_256'] is not None])
    if args.out:
        replay(args, cases, index)


if __name__ == '__main__':
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        sys.exit(f'Boundary check failed. {exc}')
