"""Frozen evaluation-only root perturbations and static geometric qualification."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch


def make_manifest():
    scenarios = []
    for split, seed in (('validation',20261116),('final_test',20261117)):
        rng = np.random.default_rng(seed)
        for index, values in enumerate(rng.uniform(-1,1,(20,3))):
            scenarios.append({'id':f'{split}_{index:02d}','split':split,
                              'root_xy_m':(values[:2]*.01).tolist(),
                              'root_yaw_rad':float(values[2]*math.pi/180)})
    return {'protocol':'root-perturbation-v1-20261116','start_frame':0,
            'limits':{'root_xy_each_m':.01,'root_yaw_rad':math.pi/180},
            'qualification':'No new penetration over 1mm and no existing pair worsened by over 1mm; '
                'joint limits must not worsen. Baseline overlap remains explicitly reported, not certified valid.',
            'scenarios':scenarios}


def load_scenarios(path, split, ids=None):
    data = json.loads(path.read_text())
    if data['protocol'] != 'root-perturbation-v1-20261116' or data['start_frame'] != 0:
        raise ValueError('Unknown perturbation protocol')
    selected = [row for row in data['scenarios'] if row['split']==split and (ids is None or row['id'] in ids)]
    if ids is not None and set(ids) != {r['id'] for r in selected}:
        raise ValueError('Requested scenario is absent from selected split')
    if not selected or len({r['id'] for r in data['scenarios']}) != len(data['scenarios']):
        raise ValueError('Empty or duplicate scenario selection')
    for row in selected:
        xy = np.asarray(row['root_xy_m']); yaw = row['root_yaw_rad']
        if xy.shape!=(2,) or not np.isfinite(xy).all() or (np.abs(xy)>.01).any() or not math.isfinite(yaw) or abs(yaw)>math.pi/180:
            raise ValueError('Perturbation exceeds the frozen bounds')
    return selected


def perturbed_state(state, scenario):
    from supermimic.kinematics.rotations import quat_mul
    result = state.clone()
    result[:2] += result.new_tensor(scenario['root_xy_m'])
    half = scenario['root_yaw_rad']/2
    rotation = result.new_tensor([math.cos(half),0,0,math.sin(half)])
    result[3:7] = quat_mul(rotation,result[3:7])
    return result


def static_geometry(model, io, state):
    data = mujoco.MjData(model)
    s = state.detach().cpu().double().numpy()
    data.qpos[io.robot_q.cpu().numpy()] = s[:36]
    data.qpos[io.box_q.cpu().numpy()] = s[71:78]
    data.qvel[io.robot_v.cpu().numpy()] = s[36:71]
    data.qvel[io.box_v.cpu().numpy()] = s[78:84]
    mujoco.mj_forward(model,data)
    if not all(np.isfinite(a).all() for a in (data.qpos,data.qvel,data.qacc)):
        raise ValueError('Nonfinite perturbed initial forward')
    penetration = {}
    for contact in data.contact:
        if contact.dist < 0:
            pair = '|'.join(sorted((model.geom(contact.geom1).name,model.geom(contact.geom2).name)))
            penetration[pair] = max(penetration.get(pair,0.),float(-contact.dist))
    excess = []
    for jid in range(model.njnt):
        if model.jnt_limited[jid] and model.jnt_type[jid]==mujoco.mjtJoint.mjJNT_HINGE:
            q = data.qpos[model.jnt_qposadr[jid]]; lo,hi=model.jnt_range[jid]
            excess.append(max(float(lo-q),float(q-hi),0.))
    return {'penetration_by_pair_m':penetration,'joint_limit_excess_magnitude':max(excess,default=0.)}


def qualify(trainer, scenario):
    state = trainer.recorder.cache.states[0]
    io = trainer.recorder.io; model = trainer.env.raw.sim.mj_model
    baseline = static_geometry(model,io,state)
    candidate = static_geometry(model,io,perturbed_state(state,scenario))
    a,b = baseline['penetration_by_pair_m'],candidate['penetration_by_pair_m']
    worsening = {pair:depth-a.get(pair,0.) for pair,depth in b.items() if depth-a.get(pair,0.)>.001}
    accepted = not worsening and candidate['joint_limit_excess_magnitude']<=baseline['joint_limit_excess_magnitude']+1e-6
    return {'scenario':scenario,'qualified_relative_to_baseline':accepted,
            'absolute_physical_validity':'NOT_ESTABLISHED' if max(a.values(),default=0.)>.001 else 'STATIC_CHECK_ONLY',
            'baseline':baseline,'candidate':candidate,'new_or_worsened_overlap_m':worsening}


@torch.no_grad()
def apply_perturbation(trainer, scenario):
    r = trainer.recorder
    if trainer.env.num_envs!=1 or int(r.frame[0])!=0 or trainer.cfg.env.obs_noise:
        raise ValueError('Evaluation perturbation requires one noise-free frame0 environment')
    state = perturbed_state(r.state[0],scenario)
    r.io.write(torch.zeros(1,device=trainer.device,dtype=torch.long),state[None])
    r.state.copy_(r.io.read())
    r.history_states[:] = r.state[None]
    observation = r.observation.observation(r.state,r.previous_action,r.xi)
    r.history_observations[:] = observation[None]
    return trainer.env.observations()


if __name__=='__main__':
    p = argparse.ArgumentParser(); p.add_argument('output',type=Path)
    output = p.parse_args().output
    with output.open('x') as stream:
        stream.write(json.dumps(make_manifest(),indent=2)+'\n')
