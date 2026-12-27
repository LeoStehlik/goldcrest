"""Separate a client's finish label from the evidence about why generation stopped.

Use the final worker command's own allowance after an answer-room continuation.
Length-sensitive behaviour is a diagnosis to test with control runs. It cannot be
deduced from one completion. This module has no effect on serving or decoding.
"""
from __future__ import annotations


def termination(*, requested, produced, api_reason=None, worker_reason=None,
                worker_limit=None, worker_count=None, repetition_guard=None,
                explicit_cancel=False, intervention=None):
    """Build content-free benchmark fields. A missing piece of evidence stays unknown.

    Supply repetition_guard only for a server diagnostic correlated with this
    request. A long run of identical tokens alone is insufficient. The number
    of tokens on the worker pipe can exceed the number consumed before STOP.
    """
    for name, value, minimum in (
        ('requested', requested, 1), ('produced', produced, 0), ('worker_limit', worker_limit, 1),
        ('worker_count', worker_count, 0), ('repetition_guard', repetition_guard, 1),
    ):
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f'bad {name} count')
    if worker_limit is not None and worker_count is not None and worker_count > worker_limit:
        raise ValueError('worker exceeded its recorded allowance')
    if worker_reason not in (None, 'eos', 'length', 'stop', 'error'):
        raise ValueError('unknown Glimmer worker finish')
    if repetition_guard is not None and explicit_cancel:
        raise ValueError('conflicting stop diagnostics')
    if repetition_guard is not None and produced is not None and repetition_guard > produced:
        raise ValueError('run length exceeds consumed tokens')

    at_cap = produced == requested if requested is not None and produced is not None else None
    cause, evidence = 'unknown', 'insufficient_evidence'
    if repetition_guard is not None:
        cause, evidence = 'repetition_guard', 'server_repeat_stop'
    elif explicit_cancel and worker_reason == 'stop':
        cause, evidence = 'cancelled', 'explicit_stop'
    elif worker_reason == 'length' and worker_limit is not None and worker_count == worker_limit:
        if at_cap and api_reason in (None, 'length', 'max_tokens'):
            cause, evidence = 'output_budget', 'worker_and_request_at_limit'
        else:
            evidence = 'worker_limit_without_request_limit'
    elif worker_reason == 'eos' and api_reason not in ('length', 'max_tokens', 'cancel'):
        cause, evidence = 'end_of_sequence', 'worker_eos'
    elif worker_reason == 'stop':
        evidence = 'worker_stop_without_cause'
    elif worker_reason == 'error':
        cause, evidence = 'worker_error', 'worker_error'
    elif explicit_cancel and worker_reason is None:
        evidence = 'cancellation_unconfirmed'
    elif worker_reason is None and api_reason is not None:
        evidence = 'api_only'
    return dict(api_finish_reason=api_reason, worker_finish=worker_reason,
                termination_cause=cause, termination_evidence=evidence,
                output_limit=requested, output_count=produced, at_output_limit=at_cap,
                worker_limit=worker_limit, worker_count=worker_count,
                repeat_stop_tokens=repetition_guard, intervention=intervention)


def direct(reason, limit, generated):
    """A single GEN/DONE exchange, without HTTP or a server continuation."""
    return termination(requested=limit, produced=generated, worker_reason=reason,
                       worker_limit=limit, worker_count=generated)
