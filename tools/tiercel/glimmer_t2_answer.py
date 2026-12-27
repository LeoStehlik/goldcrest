#!/usr/bin/env python3
"""Read one JSON request per line on stdin. Supply all evidence. No network or tool execution."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glimmer_t2_report import require, worker_args


def request(line):
    data = json.loads(line)
    require(isinstance(data, dict) and 'messages' in data and data.keys() <= {'messages', 'tools'},
            'supply messages and optional prior tool definitions')
    messages = data['messages']
    require(isinstance(messages, list) and messages, 'expected a list of messages')
    for item in messages:
        require(isinstance(item, dict) and item.get('role') in ('user', 'assistant', 'tool', 'system', 'developer'),
                'unknown message role')
        # A previous tool request may be an assistant turn with null content.
        empty_call = item['role'] == 'assistant' and item.get('content') is None and bool(item.get('tool_calls'))
        require(empty_call or isinstance(item.get('content', ''), str), 'supply text only')
    require(messages[-1]['role'] in ('user', 'tool') and messages[-1].get('content', '').strip(),
            'finish with a question or tool result')
    tools = data.get('tools')
    require(tools is None or isinstance(tools, list) and all(isinstance(t, dict) for t in tools),
            'expected a list of tool definitions')
    return messages, tools


def history(messages, tools):
    """Use the chat endpoint's handling of JSON arguments, tool names and result order."""
    from glimmer_check import g
    from serve import frontend

    frontend.use_family(g.ARCH)
    turns, definitions, _ = frontend.openai_to_messages({'messages': messages, 'tools': tools})
    return turns, definitions


def prompt_ids(messages, tools, tokenizer, template, immediate, limit):
    from glimmer_check import ANSWER, g

    text = g.render(template, messages, tools, 'xhigh')
    ids = tokenizer.encode(text + (ANSWER if immediate else ''), parse_special=True)
    require(len(ids) + limit <= 131072, 'prompt and output allowance exceed the context')
    return ids


def outcome(ids, finish, tokenizer, immediate, tools):
    from glimmer_check import g
    from glimmer_a4_check import native_events

    if finish != 'eos' or not ids or ids[-1] not in g.STOP:
        return 'incomplete', None
    if immediate:
        if any(i in g.CONTROL or i in g.STOP for i in ids[:-1]):
            return 'unexpected_header', None
        text = tokenizer.decode(ids[:-1]).strip()
    else:
        events, unread = native_events(tokenizer, ids, finish, tools)
        if unread or any(ev.kind == 'tool_call' for ev in events):
            return 'needs_tool', None
        text = ''.join(ev.text for ev in events if ev.kind == 'content').strip()
    return ('answer', text) if text else ('empty', None)


def run(args):
    from glimmer_check import ChatTemplate, Worker, g

    source = args.weights.resolve()
    target = source / 'INT4'
    tokenizer = g.tokenizer(target)
    template = ChatTemplate(target / 'chat_template.jinja')
    direct = args.mode == 'immediate'
    limit = args.max_tokens if args.max_tokens is not None else (48 if direct else 4096)
    require(1 <= limit <= 131072, 'invalid output allowance')
    profile = 'cache_prompt=0 temperature=0 dflash2=' + ('0' if args.no_draft else '1')
    report = {'runs': []}
    handle = None
    with contextlib.ExitStack() as context:
        for i, line in enumerate(sys.stdin, 1):
            messages, tools = history(*request(line))
            ids = prompt_ids(messages, tools, tokenizer, template, direct, limit)
            with contextlib.redirect_stdout(sys.stderr):
                if handle is None:
                    command, side = worker_args(source, args.adapter, draft=not args.no_draft,
                                                order=args.attention_order)
                    handle = context.enter_context(Worker(command, report))
                    require(('passes=2 ' in report['info']) == bool(side), 'worker mode mismatch')
                    require(not side or side in report['info'], 'wrong adapter')
                    selected = ['attention_order=' + args.attention_order]
                    actual = [v for v in report['info'].split() if v.startswith('attention_order=')]
                    require(actual == selected or (not actual and args.attention_order == 'auto'),
                            'wrong attention order')
                output, hit = handle.run(str(i), ids, limit, profile)
            timing = report['runs'].pop()
            require(hit == 0 and timing['fresh'] == len(ids), 'unexpected prompt reuse')
            status, text = outcome(output, timing['finish'], tokenizer, direct, tools)
            result = dict(line=i, mode=args.mode, passes=2 if side else 1, adapter=side,
                          draft=not args.no_draft, answer=text, status=status,
                          finish=timing['finish'], prompt_tokens=len(ids), output_tokens=len(output),
                          worker_s=timing['wall_s'], termination=timing['termination'])
            result['attention_order'] = args.attention_order
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='root containing INT4 and INT4-assistant')
    parser.add_argument('--adapter', type=Path, help='unpacked sidecar directory to enable the second pass')
    parser.add_argument('--mode', choices=('xhigh', 'immediate'), default='xhigh')
    parser.add_argument('--max-tokens', type=int, help='defaults to 48 for immediate or 4096 for xhigh')
    parser.add_argument('--attention-order', choices=('auto', 'whole'), default='auto',
                        help='whole requires a compatible candidate runtime')
    parser.add_argument('--no-draft', action='store_true', help='use the target only')
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as err:
        raise SystemExit(f'Glimmer answer failed. {err}') from err
