"""Test exact finite-horizon feature aliasing with fixed physical state/action/context."""
import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.policy_features import critic_features
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--trajectories', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[789, 800, 820, 838])
    p.add_argument('--state-frame', type=int, default=789)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    cfg, saved = load_play_source(PlayConfig(args.checkpoint, args.output/'runtime'))
    payload = torch.load(args.trajectories, map_location='cpu', weights_only=True)
    if payload['source_checkpoint_sha256'] != sha256(args.checkpoint) or payload['reference_sha256'] != saved['identity']['reference_sha256']:
        raise ValueError('Frozen trajectory must bind this checkpoint/reference')
    ep = next(e for e in payload['episodes'] if e['start_frame'] == 0)
    if not 0 <= args.state_frame < len(ep['transitions']):
        raise ValueError('Requested fixed physical state was not reached by this episode')
    row = ep['transitions'][args.state_frame]
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            validate_play_identity(saved, trainer.identity)
            for name in ('wm', 'policy', 'critic'):
                getattr(trainer, name).load_state_dict(saved['models'][name], strict=True)
                getattr(trainer, name).eval()
            with torch.no_grad():
                frames = torch.tensor(args.frames, device=trainer.device)
                clips = torch.zeros_like(frames)
                state = row['state'].to(trainer.device)[None].expand(len(frames), -1)
                action = row['previous_clean_action'].to(trainer.device)[None].expand(len(frames), -1)
                xi = row['xi'].to(trainer.device)[None].expand(len(frames), -1)
                ref = trainer.recorder.registry.gather(clips, frames)
                features=critic_features(state, action, ref, trainer.wm.spec, trainer.wm.support)
                if getattr(trainer.critic,'remaining_time',False):
                    from supermimic.hoi.policy_features import with_remaining_time
                    features=with_remaining_time(features,frames,trainer.recorder.registry.lengths(clips))
                inputs = (features,
                    trainer.recorder.goals(clips, frames, state), trainer.wm.spec.normalize_xi(xi),
                    trainer.wm.heads.root_error_features(state[:, :71], ref.robot))
                joined = trainer.critic.input_tensor(*inputs)
                values = trainer.critic(*inputs)
                lengths = trainer.recorder.registry.lengths(clips)-1-frames
                gamma = cfg.policy_trainer.gamma
                # This synthetic constant-reward example establishes horizon identifiability,
                # not an unobserved physical success or a Monte Carlo measurement.
                synthetic = .15*(1-gamma**lengths.double())/(1-gamma)
                result = {'protocol': 'critic-time-alias-probe-v1',
                    'checkpoint_sha256': sha256(args.checkpoint),
                    'reference_sha256': trainer.identity['reference_sha256'],
                    'trajectory_sha256': sha256(args.trajectories),
                    'fixed_state_source_frame': args.state_frame, 'reference_frames': args.frames,
                    'critic_remaining_time_enabled': getattr(trainer.critic,'remaining_time',False),
                    'input_width': joined.shape[-1],
                    'max_abs_input_difference_from_first': (joined-joined[0]).abs().amax(-1).tolist(),
                    'input_exact_equal_to_first': [(joined[i] == joined[0]).all().item() for i in range(len(frames))],
                    'frozen_value_predictions': values.tolist(),
                    'remaining_transitions': lengths.tolist(), 'gamma': gamma,
                    'synthetic_constant_reward': .15,
                    'synthetic_finite_horizon_return': synthetic.tolist(),
                    'physical_steps': 0, 'optimizer_updates': dict(trainer.learning_safety.steps),
                    'scope': 'Same observed physical state, previous action and xi, only reference time changed. '
                             'Equal inputs prove absent horizon information for this state/reference pair. '
                             'Synthetic returns illustrate representational conflict, not a measured causal explanation of collapse.'}
            assert not any(trainer.learning_safety.steps.values())
            (args.output/'time_alias.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps(result), flush=True)
        finally:
            trainer.close()


if __name__ == '__main__':
    main()
