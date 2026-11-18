"""Diagnose frozen WM reproduction across explicit matmul precision modes.

This does not fit parameters, run physics, or relax the fixed validation gate.
"""

import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.world_model import JointWorldModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    data = torch.load(args.data, map_location='cpu', weights_only=True)
    assert sha256(args.checkpoint) == data['source_checkpoint_sha256']
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    wm = JointWorldModel(cfg.world_model, None, 'cuda:0')
    wm.load_state_dict(saved['models']['wm'], strict=True)
    wm.eval()
    branch = data['branches'][0]
    initial = branch['initial_state'].cuda()
    actions = branch['executed_actions'].cuda()
    context = data['context'].cuda()
    before = torch.backends.cuda.matmul.allow_tf32
    results = []
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for repeat in range(2):
            state = initial.clone()
            for step in range(1, 9):
                state = wm.predict(state, actions[step-1], context)
                if step not in (1, 8):
                    continue
                expected = branch['records'][0 if step == 1 else 1]['predicted_state'].cuda()
                delta = (state-expected).abs()
                failed = delta > 2e-6+2e-6*expected.abs()
                results.append({'tf32': tf32, 'repeat': repeat, 'step': step,
                                'max_abs': float(delta.max()),
                                'robot_joint_velocity_max_abs': float(delta[:,42:71].max()),
                                'box_position_max_abs': float(delta[:,71:74].max()),
                                'mismatched_values_at_existing_gate': int(failed.sum()),
                                'total_values': delta.numel()})
    torch.backends.cuda.matmul.allow_tf32 = before
    result = {'checkpoint_sha256': sha256(args.checkpoint),
              'fixed_data_sha256': sha256(args.data), 'script_sha256': sha256(Path(__file__)),
              'original_allow_tf32': before, 'optimizer_updates': 0, 'physical_steps': 0,
              'results': results}
    (args.output/'reproduction.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
