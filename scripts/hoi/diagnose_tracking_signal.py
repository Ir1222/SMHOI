"""CPU analysis of original global-anchor reward on saved physical trajectories.

No reward changes, fitting, rollout or new pass threshold. Reports the existing
exponential reward's geometric signal on measured states, not Actor gradients.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from supermimic.data.motion_convert import load_g1_model
from supermimic.envs.mdp.rewards import TrackingRewardCfg, tracking_reward_terms
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY
from supermimic.hoi.reference import ReferenceClip, sha256
from supermimic.hoi.tracking_reward import safe_squared_orientation_error
from supermimic.kinematics.g1_fk import G1Kinematics


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluations', type=Path, nargs='+', required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists() and not args.output.with_suffix('.png').exists()
    ref = ReferenceClip(args.reference)
    names = ref.arrays['body_names'].tolist()
    root_index, anchor_index = names.index(ROOT_BODY), names.index(ANCHOR_BODY)
    fk = G1Kinematics(load_g1_model(), device='cpu')
    cfg = TrackingRewardCfg()
    reference_root = ref.arrays['body_pos_w'][:, root_index]
    reference_anchor = ref.arrays['body_pos_w'][:, anchor_index]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    axes[0, 0].plot(reference_root[:, 0], reference_root[:, 1], '--', color='black', label='Full reference (839 intervals)')
    axes[1, 0].plot(np.arange(1, 840)*.02, reference_root[1:, 2], '--', color='black', label='Reference')
    results = []
    for i, path in enumerate(args.evaluations):
        report = json.loads(path.read_text())
        trajectory_path = path.parent/'trajectories.pt'
        payload = torch.load(trajectory_path, map_location='cpu', weights_only=True)
        assert payload['reference_sha256'] == sha256(args.reference)
        assert payload['source_checkpoint_sha256'] == report['checkpoint_sha256']
        episode = next(e for e in payload['episodes'] if e['start_frame'] == 0)
        summary = next(e for e in report['episodes'] if e['start_frame'] == 0)
        states = torch.stack([row['next_state'] for row in episode['transitions']])
        assert len(states) == summary['steps']
        frames = torch.arange(1, len(states)+1)
        bodies = fk(states[:, :36], states[:, 36:71])
        anchor = fk.body_index(ANCHOR_BODY)
        positions = bodies['pos'][:, anchor]
        errors = (positions-torch.tensor(reference_anchor[frames.numpy()].copy())).norm(dim=-1)
        normalized_score = torch.exp(-errors.square()/cfg.std_root_pos**2)
        reward = cfg.dt*cfg.w_root_pos*normalized_score
        # This is the magnitude of d reward / d actual-anchor-position, with
        # reference fixed, NOT d reward / d action or d Actor parameters.
        spatial_derivative = 2*errors/cfg.std_root_pos**2*reward
        assert torch.isfinite(spatial_derivative).all()
        # Check our displayed scalar and analytic spatial derivative against the
        # production reward function and autograd on the same actual states.
        with torch.enable_grad():
            anchor_position = positions.detach().clone().requires_grad_()
            kwargs = {}
            for field, ref_field in [('pos', 'body_pos_w'), ('quat', 'body_quat_w'),
                                     ('lin_vel', 'body_lin_vel_w'), ('ang_vel', 'body_ang_vel_w')]:
                kwargs['robot_body_'+field+'_w'] = (anchor_position if field == 'pos'
                                                    else bodies[field][:, anchor])[:, None]
                kwargs['ref_body_'+field+'_w'] = torch.tensor(ref.arrays[ref_field][frames.numpy(), anchor_index].copy())[:, None]
            # Actions/limits affect only other returned terms; checking the
            # independent global-position term does not require an action rollout.
            actual_reward = tracking_reward_terms(**kwargs, anchor_index=0,
                action=torch.zeros(len(states), 29), prev_action=torch.zeros(len(states), 29),
                joint_pos=states[:, 7:36], soft_limits=torch.tensor([-100., 100.]).expand(29, 2),
                cfg=cfg, orientation_error=safe_squared_orientation_error)['motion_global_root_pos']
            gradient = torch.autograd.grad(actual_reward.sum(), anchor_position)[0].norm(dim=-1)
        torch.testing.assert_close(reward, actual_reward.detach(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(spatial_derivative, gradient, atol=2e-6, rtol=2e-6)
        weight = cfg.dt*cfg.w_root_pos
        rows = [{'frame': int(f), 'anchor_error_m': float(e), 'global_position_reward': float(r),
                 'normalized_score': float(n), 'spatial_derivative_abs_per_m': float(g)}
                for f,e,r,n,g in zip(frames, errors, reward, normalized_score, spatial_derivative)]
        result = {'evaluation': str(path), 'evaluation_sha256': sha256(path),
                  'trajectories_sha256': sha256(trajectory_path), 'checkpoint_sha256': report['checkpoint_sha256'],
                  'actor_updates': report['source_actor_updates'], 'steps': len(states),
                  'end_reason': summary['end_reason'], 'mean_anchor_error_m': float(errors.mean()),
                  'mean_global_position_reward': float(reward.mean()),
                  'fraction_score_below_1e_minus4': float((normalized_score < 1e-4).float().mean()),
                  'reward_weight_dt': weight, 'sigma_m': cfg.std_root_pos,
                  'production_reward_max_abs_difference': float((reward-actual_reward.detach()).abs().max()),
                  'production_autograd_max_abs_difference': float((spatial_derivative-gradient).abs().max()),
                  'records': rows}
        results.append(result)
        label = f'{path.parent.name.removeprefix("eval_")} ({len(states)} steps)'
        color = colors[i % len(colors)]
        xy = states[:, :2].numpy()
        axes[0, 0].plot(xy[:, 0], xy[:, 1], color=color, label=label)
        axes[0, 0].scatter(xy[-1, 0], xy[-1, 1], marker='x', color=color)
        times = frames.numpy()*.02
        axes[0, 1].plot(times, errors.numpy(), color=color, label=label)
        axes[1, 0].plot(times, states[:, 2].numpy(), color=color, label=label)
        axes[1, 1].plot(times, normalized_score.numpy(), color=color, label=label)
    axes[0, 0].set(title='Actual Robot root XY; x marks episode end', xlabel='x (m)', ylabel='y (m)', aspect='equal')
    axes[0, 1].set(title='Actual anchor error against reached reference frame', xlabel='Seconds', ylabel='Position error (m)')
    axes[1, 0].set(title='Actual Robot root height', xlabel='Seconds', ylabel='Height (m)')
    axes[1, 1].set(title='Existing global-position reward / its maximum', xlabel='Seconds', ylabel='exp(-error squared / 0.3 squared)', ylim=(-.03, 1.03))
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles, labels, fontsize=7, loc='upper left')
    figure.suptitle('Saved frame-0 physical trajectories: survival does not establish tracking')
    figure.savefig(args.output.with_suffix('.png'), dpi=160)
    plt.close(figure)
    assert not torch.cuda.is_initialized()
    output = {'reference_sha256': sha256(args.reference), 'script_sha256': sha256(Path(__file__)),
              'anchor_body': ANCHOR_BODY, 'evaluations': results, 'gpu_initialized': False,
              'optimizer_updates': 0, 'physical_steps': 0,
              'meaning': 'Post-hoc descriptive analysis of the existing original exponential position reward on saved actual trajectories. '
                         'The 1e-4 score level describes attenuation, not a task threshold. '
                         'The spatial derivative excludes WM/Actor Jacobians and does not diagnose a causal training failure.'}
    with args.output.open('x') as stream:
        stream.write(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps([{k:v for k,v in result.items() if k!='records'} for result in results]))


if __name__ == '__main__':
    main()
