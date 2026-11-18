"""Physical metrics and predeclared success gates, independent of training reward."""

import numpy as np
import torch
import json


PHASES = {'approach': (1, 259), 'carry': (260, 489), 'place': (490, 549),
          'release': (550, 619), 'return': (620, 839)}


def summary(x):
    x = np.asarray(x)
    return {'mean': float(x.mean()), 'p95': float(np.quantile(x, .95)), 'max': float(x.max())}


@torch.no_grad()
def tracking_metrics(trainer, episode, measured):
    from supermimic.envs.mdp.rewards import reanchor_reference
    from supermimic.kinematics.rotations import quat_apply, quat_conjugate, quat_mul, rotvec_from_quat
    from supermimic.hoi.training_scene import profile_manifest
    from diagnose_placement import geometry_model, pose_metrics
    import mujoco

    rows = episode['transitions']
    states = torch.stack([r['next_state'] for r in rows]).to(trainer.device)
    frames = torch.arange(episode['start_frame'] + 1, episode['start_frame'] + 1 + len(rows), device=trainer.device)
    ref = trainer.recorder.registry.gather(torch.zeros_like(frames), frames)
    cache = trainer.recorder.cache.frames(frames)
    bodies = trainer.wm.heads.robot_bodies(states[:, :71])
    anchor = trainer.wm.heads.anchor_index
    rel_pos, _ = reanchor_reference(ref.robot.body_pos_w, ref.robot.body_quat_w,
                                    ref.robot.body_pos_w[:, anchor], ref.robot.body_quat_w[:, anchor],
                                    bodies['pos'][:, anchor], bodies['quat'][:, anchor])
    def angle(a, b):
        return rotvec_from_quat(quat_mul(quat_conjugate(a), b)).norm(dim=-1)
    def yaw(q):
        w, x, y, z = q.unbind(-1)
        return torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    dyaw = yaw(states[:, 3:7]) - yaw(cache[:, 3:7])
    columns = {
        'root_xy_m': (states[:, :2] - cache[:, :2]).norm(dim=-1),
        'root_yaw_rad': torch.atan2(dyaw.sin(), dyaw.cos()).abs(),
        'root_orientation_rad': angle(cache[:, 3:7], states[:, 3:7]),
        'body_global_position_m': (bodies['pos'] - ref.robot.body_pos_w).norm(dim=-1).mean(-1),
        'body_relative_position_m': (bodies['pos'] - rel_pos).norm(dim=-1).mean(-1),
        'body_global_orientation_rad': angle(ref.robot.body_quat_w, bodies['quat']).mean(-1),
        'joint_rmse_rad': (states[:, 7:36] - cache[:, 7:36]).square().mean(-1).sqrt(),
        'box_position_m': (states[:, 71:74] - ref.box.position).norm(dim=-1),
        'box_orientation_rad': angle(ref.box.quaternion, states[:, 74:78]),
        'box_linear_velocity_m_s': (states[:, 78:81] - cache[:, 78:81]).norm(dim=-1),
        'box_angular_velocity_rad_s': (quat_apply(states[:, 74:78], states[:, 81:84])
                                      - quat_apply(cache[:, 74:78], cache[:, 81:84])).norm(dim=-1),
    }
    columns = {k: v.cpu().numpy() for k, v in columns.items()}
    reached = states.cpu().numpy(); frame_np = frames.cpu().numpy()
    result = {'all': {k: summary(v) for k, v in columns.items()}, 'phases': {}}
    for name, (lo, hi) in PHASES.items():
        mask = (frame_np >= lo) & (frame_np <= hi)
        result['phases'][name] = {'reached_steps': int(mask.sum()), 'complete': bool((frame_np == hi).any()),
                                  'errors': {k: summary(v[mask]) for k, v in columns.items()} if mask.any() else None}
    manifest = profile_manifest(trainer.cfg.profile)
    final_reference = trainer.recorder.cache.states[-1, 71:74].cpu().numpy()
    target = min(manifest['supports'], key=lambda s: np.linalg.norm(np.asarray(s['root_pos_world'][:2]) - final_reference[:2]))
    model = geometry_model(manifest); data = mujoco.MjData(model)
    tail = reached[frame_np >= 790]
    placement = None
    if len(tail) == 50 and measured['end_reason'] == 'clip_end':
        geometry = [pose_metrics(model, data, manifest, s[71:74], s[74:78], target) for s in tail]
        drift = float(np.linalg.norm(tail[:, 71:74] - tail[0, 71:74], axis=-1).max())
        signed = np.array([r['box_support_signed_distance_m'] for r in geometry])
        margins = np.array([r['com_margin_min_m'] for r in geometry])
        speed = float(np.linalg.norm(tail[:, 78:81], axis=-1).max())
        placement = {'target': target['name'], 'tail_steps': len(tail), 'drift_m': drift,
                     'max_speed_m_s': speed, 'min_com_margin_m': float(margins.min()),
                     'signed_distance_min_m': float(signed.min()), 'signed_distance_max_m': float(signed.max()),
                     'stable': bool(drift <= .02 and speed <= .05 and (margins >= 0).all()
                                    and (signed >= -.005).all() and (signed <= .003).all()),
                     'evidence': 'Observed poses/velocity and reconstructed support geometry; no measured support force claim.'}
    complete = measured['end_reason'] == 'clip_end' and len(rows) == 839 - episode['start_frame']
    carry = (frame_np >= 260) & (frame_np <= 549)
    contact = measured['contact_bilateral']['recall']
    task = bool(episode['start_frame'] == 0 and complete and placement is not None and placement['stable']
                and contact is not None and contact >= .90 and carry.any() and (columns['box_position_m'][carry] <= .30).all())
    e = result['all']
    result.update(placement=placement, final_box_error_m=float(columns['box_position_m'][-1]),
                  task_success=task if episode['start_frame'] == 0 else None,
                  tracking_gate_pass=bool(task and e['root_xy_m']['mean'] <= .15 and e['root_xy_m']['p95'] <= .30
                      and e['root_yaw_rad']['mean'] <= np.deg2rad(10) and e['root_yaw_rad']['p95'] <= np.deg2rad(20)
                      and e['box_position_m']['mean'] <= .06 and e['box_position_m']['p95'] <= .12
                      and columns['box_position_m'][-1] <= .05),
                  protocol='tracking-v1-20261116',
                  task_definition='frame0 clip-end + carry error <=30cm throughout frames260..549 + bilateral recall>=.90 + stable final support')
    # Additional measurements do not change the frozen v1 task/tracking gates.
    limits=trainer.wm.heads.soft_limits
    exceed=(limits[:,0]-states[:,7:36]).clamp_min(0)+(states[:,7:36]-limits[:,1]).clamp_min(0)
    actions=torch.stack([r['executed_action'] for r in rows])
    previous=torch.cat((rows[0]['previous_clean_action'][None],actions[:-1]),0)
    from supermimic.hoi.contact_validation import actual_contact
    from supermimic.hoi.training_scene import CALIBRATION
    calibration=json.loads(CALIBRATION.read_text())
    contact=actual_contact(torch.stack([r['force_raw_world'] for r in rows]).numpy(),
                           calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
    contacted=frame_np[contact['any']]
    tail_mask=frame_np>=790
    result['motion_quality']={
        'protocol':'action-limit-release-v1-20261116',
        'max_joint_soft_limit_excess_rad':summary(exceed.amax(-1).cpu().numpy()),
        'joint_limit_violation_frame_fraction':float((exceed>0).any(-1).float().mean()),
        'executed_action_delta_l2':summary((actions-previous).norm(dim=-1).numpy()),
        'executed_action_abs_max':summary(actions.abs().amax(-1).numpy()),
        'last_observed_hand_contact_frame':int(contacted[-1]) if len(contacted) else None,
        'tail_hand_contact_fraction':float(contact['any'][tail_mask].mean()) if tail_mask.any() else None,
        'action_units':'normalized joint-position control; delta between consecutive executed controls',
        'gate_impact':'diagnostic only; predeclared tracking-v1 gates unchanged',
    }
    return result
