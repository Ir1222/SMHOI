"""Read-only CPU comparison of a live anchor run and the frozen pre-anchor run.

Writes only this analysis directory; does not load CUDA or touch the trainer.
Live files are captured to immutable byte prefixes before interpreting records.
"""
from pathlib import Path
from datetime import datetime
from collections import deque
import hashlib
import json
import math
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = {'previous': ROOT/'logs/hoi_refined_full_v3_continue', 'anchor': ROOT/'logs/hoi_refined_anchor_v1'}
PHASES = [(0,259,'0-259'), (260,349,'260-349'), (350,429,'350-429'),
          (430,549,'430-549'), (550,699,'550-699'), (700,839,'700-839')]
source = {'captured_at': datetime.now().astimezone().isoformat(), 'files': {}}


def snapshot(path, dest):
    """Capture an append-only file up to its observed length, not future writes."""
    size = path.stat().st_size
    with path.open('rb') as f:
        data = f.read(size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    source['files'][str(path.relative_to(ROOT))] = {'captured_bytes': len(data),
        'sha256_prefix': hashlib.sha256(data).hexdigest(), 'snapshot': str(dest.relative_to(OUT))}


def jsonlines(path):
    rows = []
    with path.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Only an incomplete trailing append may be ignored.
                if f.read():
                    raise
    return rows


for name, directory in RUNS.items():
    target = OUT/'snapshot'/name
    for file in ('config.json','identity.json','startup.json','learning.jsonl','prediction.jsonl'):
        snapshot(directory/file, target/file)
    if name == 'anchor':
        for file in ('global_tracking.jsonl','initialization.json','reached_geometry.jsonl'):
            snapshot(directory/file, target/file)
    for path in (directory/'tb').glob('events*'):
        snapshot(path, target/'tb'/path.name)

tb = {}
for name in RUNS:
    ea = EventAccumulator(str(OUT/'snapshot'/name/'tb'), size_guidance={'scalars':0}).Reload()
    tb[name] = {tag: [{'step': e.step,'value':e.value,'wall_time':e.wall_time} for e in ea.Scalars(tag)]
                for tag in ea.Tags()['scalars']}
tracking = jsonlines(OUT/'snapshot/anchor/global_tracking.jsonl')
required = ['train/episode_len','train/episode_norm_return','updates/actor','policy/imag_r/box_pos']
cutoff = min([tb['anchor'][t][-1]['step'] for t in required] + [tracking[-1]['iteration']])
tb['anchor'] = {k:[r for r in v if r['step']<=cutoff] for k,v in tb['anchor'].items()}
tracking = [r for r in tracking if r['iteration']<=cutoff]
old_end = tb['previous']['train/episode_len'][-1]['step']
(OUT/'tb_scalars.json').write_text(json.dumps(tb)+'\n')


def stats(values):
    x = np.asarray(values, dtype=float)
    return {'n':len(x), 'mean':float(x.mean()), 'median':float(np.median(x)),
            'min':float(x.min()),'max':float(x.max()),'std':float(x.std())}


summary = {'captured_at':source['captured_at'], 'anchor_cutoff_iteration':cutoff,
           'previous_last_iteration':old_end,'tail10':{},'tail20':{},'anchor_blocks':{},
           'global_tracking_tail10':{},'phase_coverage':{},'previous_checkpoint_tracking':[]}
for label, n in [('tail10',10),('tail20',20)]:
    for name,data in tb.items():
        summary[label][name] = {k:stats([r['value'] for r in v[-n:]]) for k,v in data.items() if v}
for lo, hi in [(550,1000),(1001,2000),(2001,3000),(3001,cutoff)]:
    if hi < lo:
        continue
    summary['anchor_blocks'][f'{lo}-{hi}'] = {k:stats([r['value'] for r in v if lo<=r['step']<=hi])
        for k,v in tb['anchor'].items() if any(lo<=r['step']<=hi for r in v)}
for key in tracking[-1].keys()-{'iteration'}:
    summary['global_tracking_tail10'][key] = stats([r[key] for r in tracking[-10:] if key in r])

# Observed reached reference frames; these are occupancy samples, not reset starts.
coverage_series = {}
for name in RUNS:
    geometry = OUT/'snapshot/anchor/reached_geometry.jsonl' if name=='anchor' else RUNS[name]/'reached_geometry.jsonl'
    aggregates=[]
    with geometry.open() as f:
        for line in f:
            try:
                d=json.loads(line)
            except json.JSONDecodeError:
                if f.read(): raise
                break
            if name=='anchor' and d['iteration']>cutoff: continue
            frames=np.array([r['reached_frame'] for r in d['worlds']])
            penetration=np.array([-r['min_distance_m'] for r in d['worlds']])
            counts=[int(((frames>=lo)&(frames<=hi)).sum()) for lo,hi,_ in PHASES]
            aggregates.append({'iteration':d['iteration'],'phase_counts':counts,'worlds':len(frames),
                'min_frame':int(frames.min()),'max_frame':int(frames.max()),
                'frame_550plus_fraction':float((frames>=550).mean()),
                'penetration_gt_1cm_fraction':float((penetration>.01).mean()),
                'penetration_p99_m':float(np.quantile(penetration,.99))})
    coverage_series[name]=aggregates
    tail=aggregates[-10:]
    counts=np.sum([r['phase_counts'] for r in tail],axis=0)
    summary['phase_coverage'][name]={'log_boundaries':[r['iteration'] for r in tail],
        'sampled_world_states':int(counts.sum()), 'reference_frame_min':min(r['min_frame'] for r in tail),
        'reference_frame_max':max(r['max_frame'] for r in tail),
        'phases':{label:{'count':int(n),'fraction':float(n/counts.sum())} for n,(_,_,label) in zip(counts,PHASES)},
        'mean_550plus_fraction':float(np.mean([r['frame_550plus_fraction'] for r in tail])),
        'meaning':'occupancy of actual reached states at log boundaries, not reset-start probabilities or task success'}

# Recover baseline physical global errors with the SAME definition as the new logger.
ref=np.load(ROOT/'outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz')
from supermimic.envs.tracking_env_cfg import ROOT_BODY
root_index=ref['body_names'].tolist().index(ROOT_BODY)
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame

def physical_stats(ckpath):
    ck=torch.load(ckpath,map_location='cpu',weights_only=True,mmap=True)
    last=ck['runtime']['last_transition']; states=last['next_state']; frames=(last['frame']+1).numpy()
    root_ref=ReferenceFrame(None,None,None,None,torch.from_numpy(ref['body_pos_w'][frames,root_index].copy()),
                            torch.from_numpy(ref['body_quat_w'][frames,root_index].copy()))
    err=AnalyticHeads.root_error_features(states[:,:71],root_ref)
    values={'root_xy_m':err[:,:2].norm(dim=-1).numpy(), 'root_yaw_rad':err[:,3].abs().numpy(),
            'box_position_m':np.linalg.norm(states[:,71:74].numpy()-ref['object_pos_w'][frames],axis=-1)}
    contact=ref['object_contact'][frames].astype(bool)
    result={'checkpoint':str(ckpath.relative_to(ROOT)),'iteration':ck['counters']['iteration'],
            'actor_updates':ck['optimizer_steps']['actor'],'scope':'4096 pre-reset reached states at this checkpoint only', 'groups':{}}
    for label,mask in [('all',np.ones(len(frames),bool)),('contact_on',contact),('contact_off',~contact)]+[(label,(frames>=lo)&(frames<=hi)) for lo,hi,label in PHASES]:
        result['groups'][label]={'worlds':int(mask.sum()),**{k:{'mean':float(v[mask].mean()),'p90':float(np.quantile(v[mask],.9))} for k,v in values.items()}}
    # Every retained transition has aligned next_state / frame / termination fields.
    s=ck['runtime']['sampler']; bins=s['bin_return']; hard=torch.softmax(-25*bins/18,dim=0)
    memory=.99*s['bin_memory']+.01*hard
    probability=.5/len(bins)+.4*hard+.1*memory/memory.sum(); probability/=probability.sum()
    expected_remaining=0.
    for i,p in enumerate(probability.tolist()):
        starts=np.minimum(np.arange(i*50,min((i+1)*50,840)),837)
        expected_remaining+=p*np.mean(839-starts)
    result['sampler']={'next_bin_probabilities':probability.tolist(), 'last_bin_800plus_probability':float(probability[-1]),
                       'mean_episode_length_if_all_reach_end':float(expected_remaining)}
    current_frame=ck['runtime']['recorder']['frame'];age=ck['runtime']['recorder']['age']
    starts=(current_frame-age).numpy()
    result['active_episode_start_frames']={'min':int(starts.min()),'max':int(starts.max()),'mean':float(starts.mean()),
        'frame0_count':int((starts==0).sum()),'before260_count':int((starts<260).sum())}
    return result

for iteration in (10000,15000,18350):
    summary['previous_checkpoint_tracking'].append(physical_stats(RUNS['previous']/f'hoi_{iteration:07d}.pt'))

init=json.loads((OUT/'snapshot/anchor/initialization.json').read_text())
summary['initialization']={'source_iteration':init['source_iteration'], 'source_actor_updates':init['source_optimizer_steps']['actor'],
    'additional_actor_updates':int(tb['anchor']['updates/actor'][-1]['value']),
    'source_sha256':init['source_sha256']}
summary['initialization']['lineage_actor_updates']=summary['initialization']['source_actor_updates']+summary['initialization']['additional_actor_updates']
summary['termination_counts_tail10']={}
for name in RUNS:
    m=summary['tail10'][name]
    counts={k:m['replay/'+k]['mean'] for k in ('robot_failure','object_failure','timeout','clip_end')}
    counts['clip_end_fraction_of_recorded_end_events']=counts['clip_end']/sum(counts.values())
    counts['note']='Overlapping retained replay windows: descriptive event composition, not independent episode count.'
    summary['termination_counts_tail10'][name]=counts

summary['checkpoint_available_at_capture']=sorted(p.name for p in RUNS['anchor'].glob('*.pt'))
summary['limitations']=['No current Actor checkpoint: no new frame-0 evaluation or per-hand actual force comparison.',
    'Old physical errors: checkpoint snapshots; new errors: mean of ten logged 4096-world snapshots. Not matched trajectories.',
    'Replay windows and successive observations overlap; no independent-sample confidence intervals.',
    'Extra training, optimizer/replay/sampler restart accompany anchor: not an isolated causal ablation.',
    'Contact-on is reference intent, not measured contact. Clip-end is time completion, not task success.']
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
(OUT/'coverage_series.json').write_text(json.dumps(coverage_series,indent=2)+'\n')
(OUT/'provenance.json').write_text(json.dumps(source,indent=2)+'\n')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'previous':'#67748e','anchor':'#008c95'}
fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
tags=[('train/episode_len','Completed episode length (steps)'),('train/episode_norm_return','Normalized per-step return'),
 ('policy/imag_r/box_pos','Imagined box-position reward'),('policy/imag_r/motion_global_root_pos','Imagined global root-position reward'),
 ('policy/imag_r/proximity_raw_on_mean','Imagined proximity, reference contact ON'),('policy/critic_loss','Critic loss')]
for ax,(tag,title) in zip(axs.flat,tags):
    d=tb['anchor'][tag]; x=np.array([r['step'] for r in d]); y=np.array([r['value'] for r in d])
    ax.plot(x,y,color=colors['anchor'],alpha=.3,lw=.8)
    if len(y)>=5: ax.plot(x[2:-2],np.convolve(y,np.ones(5)/5,'valid'),color=colors['anchor'],label='Anchor: 5-point mean')
    old=summary['tail10']['previous'][tag]
    ax.axhline(old['mean'],color=colors['previous'],ls='--',label='Previous: final 10-point mean')
    ax.set_title(title);ax.set_xlabel('New run control iteration');ax.grid(alpha=.15)
    if tag=='policy/critic_loss':ax.set_yscale('log')
axs[0,0].legend(fontsize=8)
fig.suptitle(f'Live anchor run through {cutoff}; initialization from previous iteration 18350')
fig.savefig(OUT/'training_comparison.png',dpi=180);plt.close(fig)

fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
baseline=summary['previous_checkpoint_tracking'][-1]['groups']
for row,phase in enumerate(('all','contact_on')):
    for col,(key,label,scale) in enumerate([('root_xy_m','Root XY error (m)',1),('root_yaw_rad','Root yaw error (deg)',180/math.pi),('box_position_m','Box position error (m)',1)]):
        ax=axs[row,col]
        xx=[r['iteration'] for r in tracking]; yy=[r[f'{phase}/{key}_mean']*scale for r in tracking]
        ax.plot(xx,yy,color=colors['anchor'],alpha=.3,lw=.8)
        ax.plot(xx[2:-2],np.convolve(yy,np.ones(5)/5,'valid'),color=colors['anchor'],label='Anchor: 5-point mean')
        ax.axhline(baseline[phase][key]['mean']*scale,color=colors['previous'],ls='--',label='Previous 18350: one snapshot')
        ax.set_title(('All worlds: ' if phase=='all' else 'Reference contact ON: ')+label)
        ax.set_xlabel('New run control iteration');ax.grid(alpha=.15)
axs[0,0].legend(fontsize=8)
fig.suptitle('Physical global errors; reset-state distribution is not a frame-0 success benchmark')
fig.savefig(OUT/'global_tracking_comparison.png',dpi=180);plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
x=np.arange(len(PHASES));w=.36
for i,name in enumerate(RUNS):
    values=[100*summary['phase_coverage'][name]['phases'][label]['fraction'] for _,_,label in PHASES]
    axs[0].bar(x+(i-.5)*w,values,w,label=name,color=colors[name])
axs[0].set_xticks(x,[label for _,_,label in PHASES]);axs[0].set_ylabel('% of observed reached states');axs[0].set_xlabel('Reference frame');axs[0].legend();axs[0].set_title('Both runs cover the later reference stages')
for name in RUNS:
    d=coverage_series[name]
    xx=np.array([r['iteration'] for r in d]);xx=xx-(old_end if name=='previous' else 0)
    axs[1].plot(xx,[100*r['frame_550plus_fraction'] for r in d],label=name,color=colors[name])
axs[1].set_xlabel('Iteration relative to migration (old ends at 0)');axs[1].set_ylabel('% reached frames >=550');axs[1].set_title('Late-phase occupancy; not successful full-task passage');axs[1].legend()
for ax in axs:ax.grid(axis='y',alpha=.15)
fig.savefig(OUT/'phase_coverage.png',dpi=180);plt.close(fig)
print(json.dumps({'cutoff':cutoff,'initialization':summary['initialization'],
                 'global_new':{k:v['mean'] for k,v in summary['global_tracking_tail10'].items()},
                 'global_old':baseline,'terminations':summary['termination_counts_tail10'],
                 'phase_coverage':summary['phase_coverage']},indent=2))
