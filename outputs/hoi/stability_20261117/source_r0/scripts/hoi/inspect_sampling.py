"""CPU-only comparison of saved reset probabilities and Replay frame occupancy."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.envs.mdp.commands import MultiClipMotionCommandCfg
from supermimic.hoi.play import _restore_config
from supermimic.hoi.training_config import HOITrainConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    defaults = MultiClipMotionCommandCfg(npz_files=[], anchor_body_name='', root_body_name='', body_names=())
    runtime = saved['runtime']
    sampler, replay, fields = runtime['sampler'], runtime['replay'], runtime['replay_fields']
    valid = replay['valid'] & fields['transition_valid']
    frames = replay['frame'][valid]
    n = sampler['bin_return'].numel()
    counts = torch.bincount(frames // defaults.bin_frames, minlength=n)
    assert counts.numel() == n
    hard = torch.softmax(-defaults.softmax_temp * sampler['bin_return'] / cfg.effective_sampler_g_max, dim=0)
    # _sample_frames updates memory before forming the distribution.
    memory = (1-defaults.memory_alpha)*sampler['bin_memory']+defaults.memory_alpha*hard
    probability = defaults.uniform_ratio/n + defaults.hard_ratio*hard + defaults.memory_ratio*memory/memory.sum()
    probability /= probability.sum()
    result = {
        'checkpoint': str(args.checkpoint), 'iteration': saved['counters']['iteration'],
        'sampling_mode': cfg.env.sampling_mode, 'sampler_g_max': cfg.effective_sampler_g_max,
        'bin_frames': defaults.bin_frames, 'softmax_temp': defaults.softmax_temp,
        'uniform_hard_memory_ratios': [defaults.uniform_ratio, defaults.hard_ratio, defaults.memory_ratio],
        'reference_frame_range_in_replay': [int(frames.min()), int(frames.max())],
        'retained_transitions': int(valid.sum()),
        'bins': [{'bin': i, 'frame_start': i*defaults.bin_frames, 'replay_transitions': int(counts[i]),
                      'replay_fraction': float(counts[i]/counts.sum()),
                      'stored_return': float(sampler['bin_return'][i]),
                      'next_return_sampler_probability': float(probability[i])} for i in range(n)],
        'meaning': 'Exact next reset-bin probability for the return mode at this frozen state. '
                   'Replay occupancy describes retained transitions, not the Actor eligible-start distribution. '
                   'No training, sampling state mutation, or policy-quality inference.',
    }
    assert not torch.cuda.is_initialized()
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
