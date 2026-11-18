"""Separate saved native training carry states by physical episode origin."""
import json
from pathlib import Path

import torch

from probe_wm_replay_failure_fit import full_snapshot
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_scene import CALIBRATION


root=Path(__file__).resolve().parents[2];out=root/'outputs/hoi/stability_20261116'
probe=out/'mc_teacher_action_probe_v2';report=json.loads((probe/'teacher_actions.json').read_text())
source=root/report['checkpoint'];cal=json.loads(CALIBRATION.read_text())
branch=torch.load(probe/'student_branch.pt',map_location='cpu',weights_only=True)
nominal=[];nominal_contacts={}
for seed in (0,1):
    path=out/f'v1_c1_mc_fork_seed0_u500/actor_0002284_seed{seed}/evaluation.json'
    e=json.loads(path.read_text())['episodes'][0]
    trajectory=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    if trajectory['source_checkpoint_sha256']!=json.loads(path.read_text())['checkpoint_sha256']:
        raise ValueError('Nominal trajectory checkpoint binding differs')
    rows=trajectory['episodes'][0]['transitions']
    if len(rows)!=839 or e['start_frame']!=0:raise ValueError('Expected full nominal episode')
    forces=torch.stack([r['force_raw_world'] for r in rows]).numpy()
    nominal_contacts[seed]=torch.from_numpy(actual_contact(forces,cal['thresholds_N_LR'],cal['occupancy_cutoffs_LR'])['bilateral'])
    nominal.append(dict(evaluation=str(path),evaluation_sha256=sha256(path),trajectory_sha256=sha256(path.with_name('trajectories.pt')),seed=seed,
        bilateral_recall_all_desired_frames=e['contact_bilateral']['recall'],task_success=e['task_success']))
with full_snapshot(source) as (saved,digest):
    if digest!=report['checkpoint_sha256']:raise ValueError('Native population source differs')
    r=saved['runtime']['recorder'];frame=r['frame'];age=r['age'];origin=frame-age
    if not torch.equal(frame,branch['initial']['frame']) or not torch.equal(r['state'],branch['initial']['state']):
        raise ValueError('Probe starts differ from saved runtime')
    if (origin<0).any():raise ValueError('Invalid episode origin')
    last=saved['runtime']['last_transition'];ids=torch.arange(len(frame))
    initial_contact=actual_contact(saved['runtime']['replay_fields']['force_raw_world'][ids,last['row']].numpy(),
                                  cal['thresholds_N_LR'],cal['occupancy_cutoffs_LR'])
    aligned=(last['frame']+1==frame)&(last['episode']==branch['initial']['episode'])
    carry=(frame>=260)&(frame<=541)
    learning_path=root/'logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/learning.jsonl'
    learning=[json.loads(line) for line in learning_path.read_text().splitlines()]
    iterations=torch.tensor([x['iteration'] for x in learning])
    counters=torch.tensor([x['optimizer_steps']['actor'] for x in learning])
    if int(counters[-1])!=saved['optimizer_steps']['actor'] or int(iterations[-1])!=saved['counters']['iteration']:
        raise ValueError('Training update history does not end at the saved native state')
    reset_iteration=saved['counters']['iteration']-age
    index=torch.searchsorted(iterations,reset_iteration,right=True)-1
    if (index[carry]<0).any():raise ValueError('Carry episode reset predates available update history')
    updates_since_reset=saved['optimizer_steps']['actor']-counters[index.clamp_min(0)]
    groups={}
    for label,select in [('all_carry',carry),('carry_from_frame0',carry&(origin==0)),('carry_from_segment',carry&(origin>0))]:
        before=select&aligned
        group=dict(initial_worlds=int(select.sum()),initial_contact_aligned_worlds=int(before.sum()),
            initial_bilateral_fraction=float(torch.from_numpy(initial_contact['bilateral'])[before].double().mean()) if before.any() else None,
            initial_left_fraction=float(torch.from_numpy(initial_contact['hands'])[before,0].double().mean()) if before.any() else None,
            start_frame_range=[int(origin[select].min()),int(origin[select].max())] if select.any() else None,
            initial_frame_histogram_260_306_489_549={label:int((select&(frame>=lo)&(frame<=hi)).sum())
                for label,lo,hi in [('early_carry_260_306',260,306),('late_carry_307_489',307,489),('place_490_541',490,541)]},
            completed_actor_updates_since_episode_reset={
                'min':int(updates_since_reset[select].min()),'max':int(updates_since_reset[select].max()),
                'mean':float(updates_since_reset[select].double().mean())} if select.any() else None,
            steps={})
        for k in (1,8):
            row=branch['records'][k-1];mask=select&row['valid']
            group['steps'][str(k)]=dict(worlds=int(mask.sum()),excluded_after_reset=int((select&~mask).sum()),
                bilateral_fraction=float(row['bilateral'][mask].double().mean()) if mask.any() else None,
                left_fraction=float(row['hands'][mask,0].double().mean()) if mask.any() else None,
                root_xy_mean_m=float(row['root_xy_m'][mask].mean()) if mask.any() else None,
                box_position_mean_m=float(row['box_position_m'][mask].mean()) if mask.any() else None)
            group['steps'][str(k)]['nominal_bilateral_reweighted_to_same_reached_frames']={
                str(seed):float(contact[row['frame'][mask]-1].double().mean()) if mask.any() else None
                for seed,contact in nominal_contacts.items()}
        groups[label]=group
    result=dict(checkpoint_sha256=digest,native_probe_sha256=sha256(probe/'student_branch.pt'),groups=groups,
        training_action_noise_std=saved['config']['env']['action_noise_std'],training_obs_noise=saved['config']['env']['obs_noise'],
        nominal_comparison=nominal,physical_steps=0,optimizer_updates=0,
        analysis_script_sha256=sha256(Path(__file__)),
        learning_history_sha256=sha256(learning_path),
        scope='Cross-sectional saved training states plus their already completed8-step frozen-policy probe; '
              'not whole training episodes. Nominal comparator is a fixed noise-free policy fromframe0 over all desired frames. '
              'Matching reached-frame reweighting controls phase frequencies, not states or action noise. '
              'Different states, action noise and within-training policy history prevent attribution to reset origin alone.')
    (out/'training_contact_population.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(groups))
