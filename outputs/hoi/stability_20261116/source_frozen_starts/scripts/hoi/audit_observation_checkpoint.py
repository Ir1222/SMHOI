"""CPU-only parity of stored collection observations and training history transforms."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.policy_features import HOIObservationAdapter
from supermimic.hoi.reference import sha256
from supermimic.hoi.state_spec import JointStateSpec
from supermimic.hoi.training_checkpoint import SCHEMA
from supermimic.hoi.training_config import HOITrainConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert saved['schema'] == SCHEMA
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    assert not cfg.env.obs_noise, 'Recorded stochastic observation noise is not reconstructed by this audit'
    runtime = saved['runtime']
    recorder = runtime['recorder']
    defaults = runtime['entity/robot']['default_joint_pos']
    assert torch.equal(defaults, runtime['action_term']['_offset'])
    assert torch.equal(defaults, defaults[:1].expand_as(defaults))
    assert torch.equal(recorder['history_states'][-1], recorder['state'])
    assert torch.equal(recorder['history_actions'][-1], recorder['previous_action'])
    spec = JointStateSpec(cfg.world_model.state_spec, cfg.world_model.object_spec, 'cpu')
    adapter = HOIObservationAdapter(spec, defaults[0])
    with torch.no_grad():
        reconstructed = adapter.history(recorder['history_states'], recorder['history_actions'], recorder['xi'])
        actual = adapter.flatten_history(recorder['history_observations'])
    delta = (actual-reconstructed).abs()
    result = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
              'script_sha256': sha256(Path(__file__)), 'worlds': cfg.env.num_envs,
              'values': actual.numel(), 'max_abs_error': float(delta.max()),
              'robot930_max_abs_error': float(delta[:, :930].max()),
              'object150_max_abs_error': float(delta[:, 930:].max()),
              'state_and_previous_action_exactly_match_latest_history': True,
              'native_action_offset_matches_observation_default': True,
              'atol': 2e-6, 'rtol': 2e-6, 'pass': False,
              'scope': 'Current saved history of every world, no observation noise. Checks the shared analytic history transform against stored collection observations; does not prove every Replay sampling path or future learned rollout is correct.',
              'gpu_initialized': torch.cuda.is_initialized(), 'physical_steps': 0, 'optimizer_updates': 0}
    try:
        assert not torch.cuda.is_initialized()
        torch.testing.assert_close(reconstructed, actual, atol=2e-6, rtol=2e-6)
        result['pass'] = True
    finally:
        with args.output.open('x') as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
