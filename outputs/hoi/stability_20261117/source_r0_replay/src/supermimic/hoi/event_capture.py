"""Observation-only full pre-WM boundaries for bounded causal investigations."""
import json
import time
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck


class EventCaptured(RuntimeError):
    """The event was saved before fitting; continuing requires an explicit branch."""


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(map(tensor_bytes, value))
    return 0


def capture_boundary(owner):
    # Release the previous current boundary before allocating a replacement.
    owner._event_boundary = None
    started = time.monotonic()
    owner._event_boundary = ck.snapshot(owner, loop_phase='before_wm')
    owner._event_boundary_seconds = time.monotonic() - started
    owner._event_sample_indices = []
    if not getattr(owner, '_event_sampling_installed', False):
        original = owner.buffer._sample_from_mask
        def sampled(*args, **kwargs):
            result = original(*args, **kwargs)
            replay = getattr(owner, '_event_replay_indices', None)
            if replay is not None:
                index = len(owner._event_sample_indices)
                if index >= len(replay):
                    raise ValueError('Recorded sampling exhausted')
                mask, n = args[:2]
                e, t = (x.to(mask.device) for x in replay[index])
                if e.numel() != n or t.numel() != n or not mask[e, t].all():
                    raise ValueError('Recorded sampling does not match the live eligible pool')
                # The ordinary draw above consumes exactly the original RNG budget.
                # This is explicit diagnostic replay, never enabled in production.
                result = e, t
            owner._event_sample_indices.append(ck.cpu_tree(result))
            return result
        owner.buffer._sample_from_mask = sampled
        owner._event_sampling_installed = True


def save_payload(path, payload):
    with Path(path).open('xb') as stream:
        torch.save(payload, stream)


def persist_boundary(owner, reason, local_path=None, *, boundary=None):
    boundary = owner._event_boundary if boundary is None else boundary
    directory = owner.log_dir / 'events'
    directory.mkdir(exist_ok=True)
    path = directory / f"before_wm_{boundary['counters']['num_updates']:07d}.pt"
    started = time.monotonic()
    if not path.exists():
        save_payload(path, boundary)
    record = {
        'reason': reason, 'boundary': str(path), 'local_diagnostic': local_path,
        'loop_phase': 'before_wm', 'pending': 'WM then policy, no extra collection or UTD debit',
        'counters': boundary['counters'], 'optimizer_steps': boundary['optimizer_steps'],
        'snapshot_seconds': owner._event_boundary_seconds,
        'tensor_bytes': tensor_bytes(boundary), 'file_bytes': path.stat().st_size,
        'write_seconds': time.monotonic() - started,
    }
    with (owner.log_dir / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    return record


def retain_tail(owner, maximum, payload):
    if maximum > getattr(owner, '_event_tail_max', -1.):
        owner._event_tail_max = maximum
        owner._event_tail = (owner._event_boundary, payload)


def persist_tail(owner):
    if not hasattr(owner, '_event_tail'):
        return
    boundary, payload = owner._event_tail
    directory = owner.log_dir / 'events'
    directory.mkdir(exist_ok=True)
    path = directory / 'maximum_tail_local.pt'
    save_payload(path, payload)
    record = persist_boundary(owner, 'budget_end_maximum_tail', str(path), boundary=boundary)
    record['maximum_abs_target'] = owner._event_tail_max
    (directory / 'no_event.json').write_text(json.dumps(record, indent=2) + '\n')
