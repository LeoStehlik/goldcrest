#!/usr/bin/env python3
"""Read the ledger trials using only the standard library. Optional local worker replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'tiercel'))
import glimmer_loop_check as check
from glimmer_termination import direct as direct_stop

SEEDS = (12252026, 2026122701, 2026122702)
FAMILIES = ('revision', 'invoice', 'routing', 'dispatch', 'priority', 'changes')
SIDE = '1e30a760d3b4937a623d75713c6cdb13f6b8e2b89d411e03d21c69abf12ea411'
SOURCE = ROOT / 'docs/bench-results/2026-12-25-glimmer-r52-gfx1151/replay.py'
DATA = ROOT / 'docs/glimmer-t2/ledger.jsonl'
require = check.require


def read(path):
    data = {}
    cases = {f'{family}-{i:02d}' for family in FAMILIES for i in range(12)}
    required = {(s, mode, arm) for s in SEEDS
                for mode in ('direct', 'xhigh') if mode == 'direct' or s != SEEDS[-1]
                for arm in ('stock', 'local150')}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        s, mode, arm, name = (r[k] for k in ('seed', 'mode', 'arm', 'name'))
        require((s, mode, arm) in required, 'unknown trial')
        require(all(type(r[k]) is int for k in ('seed', 'prompt', 'reused', 'tokens', 'accepted', 'offered')),
                'non-integer count')
        block = data.setdefault((s, mode, arm), {})
        require(name in cases and name not in block, 'duplicate or unknown question')
        require(0 < r['tokens'] <= (48 if mode == 'direct' else 4096) and r['finish'] in ('eos', 'length'),
                'invalid output accounting')
        expected_stop = direct_stop(r['finish'], 48 if mode == 'direct' else 4096, r['tokens'])
        require(all(r.get(k, object()) == v for k, v in expected_stop.items()), 'invalid termination evidence')
        require(0 <= r['accepted'] <= r['offered'] and r['reused'] == 0, 'draft or reuse count')
        require(all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] >= 0
                    for k in ('prompt_ms', 'decode_ms', 'wall_s')), 'invalid time')
        require(512 <= r['prompt'] <= 3000 and r['wall_s'] > 0, 'request dimensions')
        require(all(isinstance(r[k], str) for k in ('answer', 'expected')), 'missing label or response')
        require(all(len(r[k]) == 64 and len(bytes.fromhex(r[k])) == 32
                    for k in ('prompt_sha256', 'sha256')), 'missing digest')
        require(bool(r['expected'].strip()), 'empty answer key')
        r['right'] = r['finish'] == 'eos' and r['answer'].strip() == r['expected']
        block[name] = r
    require(data.keys() == required, 'incomplete trial set')
    for (s, mode, arm), block in data.items():
        require(set(block) == cases, 'incomplete trial')
        require(len({r['prompt_sha256'] for r in block.values()}) == len(cases), 'repeated question')
        for k, item in block.items():
            ref = data[s, mode, 'stock'][k]
            require(all(item[field] == ref[field] for field in ('expected', 'prompt_sha256', 'prompt')),
                    'unpaired prompt')
            direct = data[s, 'direct', arm][k]
            require(item['expected'] == direct['expected'], 'mode label mismatch')
            require(direct['prompt'] - item['prompt'] == (3 if mode == 'xhigh' else 0), 'wrong boundary')
    return data


def comparison(title, a, b):
    require(set(a) == set(b) and a, 'unpaired questions')
    delta = [a[k]['wall_s'] - b[k]['wall_s'] for k in a]
    wins = [k for k in a if b[k]['right'] and not a[k]['right']]
    losses = [k for k in a if a[k]['right'] and not b[k]['right']]

    def totals(rows):
        v = list(rows.values())
        return (sum(x['right'] for x in v), sum(x['tokens'] for x in v), sum(x['wall_s'] for x in v))

    x, y = totals(a), totals(b)
    print(f'{title} ({len(a)} questions)')
    print(f'  Correct {x[0]} -> {y[0]}, gained {len(wins)}, lost {len(losses)}')
    print(f'  Outputs {x[1]:,} -> {y[1]:,} tokens, wall {x[2]:.3f} -> {y[2]:.3f} s')
    print(f'  Second route faster on {sum(t > 0 for t in delta)}/{len(a)}, '
          f'median saving {statistics.median(delta):+.3f} s')
    return x, y, wins, losses


def timing_breakdown(first, second):
    """Keep wall-clock savings separate from GPU read and generation time."""
    require(set(first) == set(second) and first, 'unpaired latency sample')
    for k in first:
        require(first[k]['expected'] == second[k]['expected'], 'answer key changed across modes')
        require(first[k]['prompt'] + 3 == second[k]['prompt'], 'immediate header length')
    wall = math.fsum(first[k]['wall_s'] - second[k]['wall_s'] for k in first)
    read = math.fsum(first[k]['prompt_ms'] - second[k]['prompt_ms'] for k in first) / 1000
    generation = math.fsum(first[k]['decode_ms'] - second[k]['decode_ms'] for k in first) / 1000
    return dict(prefill=read, generation=generation, other=wall - read - generation, wall=wall)


def report(data):
    for seed in SEEDS:
        base, loop = (data[seed, 'direct', a] for a in ('stock', 'local150'))
        comparison(f'{seed} immediate, stock to T2', base, loop)
        if (seed, 'xhigh', 'stock') not in data:
            continue
        high = data[seed, 'xhigh', 'stock']
        comparison(f'{seed} xhigh, stock to T2', high, data[seed, 'xhigh', 'local150'])
        comparison(f'{seed} stock xhigh to T2 immediate', high, loop)
        parts = timing_breakdown(high, loop)
        print('  Seconds saved', ', '.join(f'{k} {v:+.3f}' for k, v in parts.items()))
        if seed == SEEDS[1]:
            for label, short in (('stock', base), ('T2', loop)):
                adaptive = {k: (short[k] if r['prompt'] <= 1400 else r) for k, r in high.items()}
                require(sum(high[k]['prompt'] <= 1400 for k in high) == 24, 'incorrect route count')
                comparison(f'{seed} stock xhigh to {label} immediate on short prompts, '
                           'ignoring worker changes', high, adaptive)


def systems(data):
    """Reconcile the direct cold, return and draft controls without loading weights."""
    ids = data['reference_ids']
    require(len(ids) == 18 and ids[-1] == 200008, 'retrieval reference size')
    expected = hashlib.sha256(struct.pack('<18I', *ids)).hexdigest()
    require(expected == '66e661e49d7796f53a4db676cbaadad1cd2d5ae316587ff7d3665ada81aa6a7c',
            'retrieval reference changed')
    require(data['positions'] == [1, 20, 40, 60, 80, 98], 'retrieval positions')
    labels = ['warm', 'cold', 'away', 'return', 'dispatch-01', 'review-grouping', 'py-gaps']
    inputs = {}
    summary = {}
    for arm in ('stock', 'local150'):
        t2 = arm == 'local150'
        reference = {}
        rates = []
        for enabled in (0, 1):
            trial = data['runs'][arm + str(enabled)]
            require(trial['adapter'] == (SIDE if t2 else None) and trial['visits'] == (68 if t2 else 52),
                    'wrong worker or adapter')
            require(trial['binary'] == check.DIGESTS[check.LOOP if t2 else check.STOCK], 'binary differs')
            require(trial['drafting'] == ('on' if enabled else 'off'), 'draft order')
            rows = trial['requests']
            require([r['label'] for r in rows] == labels, 'request order')
            for r, limit in zip(rows, (4, 96, 4, 96, 4096, 1280, 2048), strict=True):
                label = r['label']
                require(r['fresh'] + r['reused'] == r['prompt'], 'prompt accounting')
                require(r['reused'] == (100088 if label == 'return' else 0), 'cache control')
                require(inputs.setdefault(label, r['prompt_sha256']) == r['prompt_sha256'], 'different inputs')
                require(r['termination'] == direct_stop(r['finish'], limit, r['tokens']), 'stop evidence differs')
                require(r['finish'] in ('eos', 'length') and 0 < r['tokens'] <= limit, 'invalid response')
                require(0 <= r['accepted'] <= r['offered'] and (enabled or not r['offered']), 'draft counts')
                require(math.isfinite(r['decode_ms']) and r['decode_ms'] > 0, 'decode duration')
                if label in ('cold', 'return'):
                    require(r['prompt_sha256'] == data['input_sha256'] and r['prompt'] == 100088,
                            'wrong long prompt')
                    require(r['positions_correct'] == 6 and r['finish'] == 'eos' and
                            r['sha256'] == expected and r['tokens'] == len(ids), 'retrieval mismatch')
            for r in rows[4:]:
                reply = (r['sha256'], r['tokens'], r['finish'])
                require(r['matches_original'] and reference.setdefault(r['label'], reply) == reply,
                        'draft changed an answer')
            count = sum(r['tokens'] for r in rows[4:])
            rates.append(1000 * count / math.fsum(r['decode_ms'] for r in rows[4:]))
        summary[arm] = (count, *rates)
    return summary


def expected_order(order):
    return order or check.text_default(ROOT)


def verify_order(info, order):
    fields = [v for v in info.split() if v.startswith('attention_order=')]
    expected = expected_order(order)
    legacy = not fields and expected == 'auto' and check.runtime_version(ROOT) == check.VERSION
    require(fields == ['attention_order=' + expected] or legacy, 'wrong attention order')
    return expected


def worker_args(weights, adapter, draft=True, *, order=None):
    """Verify local archives before launching either research worker."""
    ordered, expected = check.verify_runtime(ROOT)
    require(order in (None, 'auto') or (order == 'whole' and ordered), 'unsupported attention order')
    weight = check.check_adapter(adapter, expected) if adapter else None
    exe = ROOT / 'bin' / (check.LOOP if weight else check.STOCK)
    command = [str(exe), '--serve', '--model', str(weights / 'INT4'), '--ctx', '131072',
               '--chunk', '2048', '--conversation-cache-mib', '4096',
               '--conversation-cache-slots', '4', '--min-free-mib', '32768']
    if ordered and order is not None:
        command.extend(['--attention-order', order])
    if weight:
        command.extend(['--loop-adapter', str(weight)])
    if draft:
        command.extend(['--dflash-model', str(weights / 'INT4-assistant')])
    return command, check.sha(weight) if weight else None


def replay(args, data):
    """Use the exact R5.2 prompt factory and require a matching digest for every input."""
    saved, start = sys.argv, Path.cwd()
    try:
        os.chdir(ROOT)
        sys.argv = ['replay.py', '--weights', str(args.weights.resolve())]
        generate = runpy.run_path(str(SOURCE))['make']
        require(generate.__globals__['SEED'] == SEEDS[0], 'base seed differs')
        generate.__globals__['SEED'] = args.seed
        jobs = generate(args.mode == 'xhigh')
    finally:
        sys.argv = saved
        os.chdir(start)
    from glimmer_a4_check import visible
    from glimmer_check import g, Worker, digest

    arm = 'local150' if args.adapter else 'stock'
    pair = args.seed, args.mode, arm
    require(pair in data, 'this seed and mode are unavailable')
    reference = data[pair]
    require({q['name'] for q in jobs} == reference.keys() and len(jobs) == len(reference),
            'generator did not reproduce the full set')
    for q in jobs:
        r = reference[q['name']]
        require(q['expected'] == r['expected'] and q['sha'] == digest(q['ids']) == r['prompt_sha256'],
                'tokenizer, template or label mismatch')
    print(f'Checked all {len(jobs)} input hashes and labels. Seed {args.seed}, {args.mode}.')
    if not args.out:
        return
    weights = args.weights.resolve()
    command, side = worker_args(weights, args.adapter, order=args.attention_order)
    require(not side or side == SIDE, 'this run used the local update 150 adapter')
    tokenizer = g.tokenizer(weights / 'INT4')
    info, different, correct = {'runs': []}, [], 0
    if args.case:
        jobs = [q for q in jobs if q['name'] == args.case]
        require(len(jobs) == 1, 'unknown case')
    reasoning = args.mode == 'xhigh'
    with args.out.open('x') as out, Worker(command, info) as worker:
        require(('passes=2 ' in info['info']) == bool(args.adapter), 'wrong worker mode')
        selected = verify_order(info['info'], args.attention_order)
        if args.adapter:
            require(SIDE in info['info'], 'wrong sidecar')
        for q in jobs:
            name = q['name']
            ids, reused = worker.run(name, q['ids'], 4096 if reasoning else 48,
                                     'cache_prompt=0 temperature=0 dflash2=1')
            rec = info['runs'][-1]
            require(reused == 0 and rec['fresh'] == len(q['ids']), 'unexpected cache hit')
            response = visible(tokenizer, ids, reasoning, rec['finish'])
            ok = rec['finish'] == 'eos' and response == q['expected']
            correct += int(ok)
            ref = reference[name]
            same = (all(rec[k] == ref[k] for k in ('prompt_sha256', 'sha256', 'tokens', 'finish'))
                    and response == ref['answer'] and ok == ref['right'])
            if not same:
                different.append(name)
            item = dict(rec, name=name, seed=args.seed, arm=arm, mode=args.mode,
                        expected=q['expected'], answer=response, right=ok, matches=same, attention_order=selected)
            item.update(direct_stop(rec['finish'], 4096 if reasoning else 48, rec['tokens']))
            print(json.dumps(item, sort_keys=True), file=out, flush=True)
    print(f'{correct}/{len(jobs)} correct. {len(different)} changed output hashes or terminations.')
    require(not different, 'differences on ' + ', '.join(different))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='root containing INT4 and INT4-assistant')
    parser.add_argument('--seed', type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument('--mode', choices=('immediate', 'xhigh'), default='immediate')
    parser.add_argument('--adapter', type=Path, help='unpacked directory for the T2 comparison')
    parser.add_argument('--case', help='optionally run just one question, e.g. invoice-06')
    parser.add_argument('--attention-order', choices=('auto', 'whole'),
                        help='override the worker default for live runs against the original ledger')
    parser.add_argument('--out', type=Path, help='start a worker and write results to a new file')
    args = parser.parse_args()
    if args.mode == 'immediate':
        args.mode = 'direct'  # The R5.2 fixture name.
    if (args.out or args.adapter or args.case) and not args.weights:
        parser.error('specify --weights when checking or running models')
    if args.attention_order and not args.out:
        parser.error('--attention-order needs --out')
    if args.case and not args.out:
        parser.error('--case needs --out')
    data = read(DATA)
    if args.weights:
        args.weights = args.weights.resolve()
        replay(args, data)
    else:
        print("Archived v2026.12.1 measurements. No worker invoked.")
        report(data)
        measurements = systems(json.loads(DATA.with_name('systems.json').read_text()))
        for arm, (n, plain, draft) in measurements.items():
            print(f'{arm} on three prompts, {n:,} matched IDs. '
                  f'Decode {plain:.2f} to {draft:.2f} tokens/s with DFlash enabled.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as err:
        raise SystemExit(f'Glimmer T2 check failed. {err}') from err
