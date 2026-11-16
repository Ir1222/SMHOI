"""Read-only per-update audit; writes summaries and figures, never loads a model."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = {'v1': 'hoi_refined_anchor_v1', 'resumed': 'hoi_refined_anchor_v1_continue',
        'continuous': 'hoi_refined_anchor_v2_6h_continuous'}
WINDOWS = [(4000,5000),(9000,10000),(10000,11000),(11000,12000),
           (12000,13000),(13000,14000),(14000,15000),(15000,16000),(18000,19000),(18600,19600)]
KEYS = ['critic_loss','critic_target_min','critic_target_mean','critic_value_mean',
        'critic_value_max','policy_grad_norm','imag_objective','imag_return_undisc',
        'imag_survival_H','action_abs_mean','imag_r/action_rate_l2',
        'imag_r/robot_positive','imag_r/box_total','imag_r/proximity_weighted',
        'imag_r/motion_global_root_pos','imag_r/motion_global_root_ori',
        'imag_r/motion_body_lin_vel','imag_r/motion_body_ang_vel',
        'imag_r/box_error/position_m2','imag_r/valid_length_mean']

def read(p):
    with p.open() as f: return [json.loads(s) for s in f if s.strip()]

def stats(v):
    a=np.asarray(v,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p01=float(np.quantile(a,.01)),p99=float(np.quantile(a,.99)),
                min=float(a.min()),max=float(a.max())) if len(a) else None

def select(r):
    return {'iteration':r['iteration'],'actor_updates':r['optimizer_steps']['actor'],
            'policy':{k:r['policy'][k] for k in KEYS},'wm':r['wm'],
            'gradient_norm_after_clipping':r['gradient_norm_after_clipping']}

def main():
    OUT.mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    report={}; raw={}
    for label,name in RUNS.items():
        path=ROOT/'logs'/name
        allrows=read(path/'learning.jsonl'); rows=[r for r in allrows if r['policy']]
        raw[label]=rows
        tracking=read(path/'global_tracking.jsonl')
        ea=EventAccumulator(str(path/'tb'),size_guidance={'scalars':0});ea.Reload()
        tags=[k for k in ea.Tags()['scalars'] if k.startswith(('train/','sampler/')) or k in ['lr','policy/critic_loss','wm/online_nse_8step']]
        tb={k:[{'iteration':e.step,'value':e.value} for e in ea.Scalars(k)] for k in tags}
        windows={}
        for lo,hi in WINDOWS:
            chosen=[r for r in rows if lo<=r['iteration']<hi]
            if not chosen: continue
            real=[r for r in tracking if lo<=r['iteration']<hi]
            windows[f'{lo}-{hi}']={'policy':{k:stats([r['policy'][k] for r in chosen]) for k in KEYS},
                 'wm':{k:stats([r['wm'][k] for r in chosen]) for k in chosen[0]['wm']},
                 'tracking':{k:stats([r[k] for r in real]) for k in real[0] if k!='iteration'} if real else {},
                 'tb':{k:stats([r['value'] for r in v if lo<=r['iteration']<hi]) for k,v in tb.items()}}
        events=[r for r in rows if r['policy']['critic_target_min'] < -100 or r['policy']['critic_loss']>100 or r['policy']['policy_grad_norm']>1]
        phase_rows=[]
        with (path/'reached_geometry.jsonl').open() as f:
            for line in f:
                d=json.loads(line); frames=np.array([w['reached_frame'] for w in d['worlds']])
                phase_rows.append({'iteration':d['iteration'],'max_penetration_m':d['max_penetration_m'],
                    **{k:float(((frames>=lo)&(frames<=hi)).mean()) for k,(lo,hi) in
                       {'pre':(0,259),'carry':(260,489),'place':(490,549),'release':(550,619),'tail':(620,839)}.items()}})
        peak=max(rows,key=lambda r:r['policy']['critic_loss'])
        report[label]={'path':str(path.relative_to(ROOT)),'config':json.loads((path/'config.json').read_text()),
          'learning_sha256':hashlib.sha256((path/'learning.jsonl').read_bytes()).hexdigest(),
          'range':[rows[0]['iteration'],rows[-1]['iteration']], 'windows':windows,
          'events':[select(r) for r in events], 'peak_critic':select(peak),
          'peak_neighborhood':[select(r) for r in rows if abs(r['iteration']-peak['iteration'])<=30],
          'all_policy_stats':{k:stats([r['policy'][k] for r in rows]) for k in KEYS},
          'phase_occupancy':phase_rows,'tb':tb}
        print(label,'events',len(events),'critic_peak',peak['iteration'],peak['policy']['critic_loss'],flush=True)
        for window,d in windows.items():
            print(window,{k:round(d['policy'][k]['median'],6) for k in
                ['critic_loss','imag_objective','imag_return_undisc','imag_r/robot_positive','imag_r/box_total']},
                'box_m',round(d['tracking'].get('all/box_position_m_mean',{}).get('mean',0),4),flush=True)
    plays=[]
    for p in sorted((ROOT/'logs/hoi_policy_play').glob('*/policy_play.json')):
        d=json.loads(p.read_text())
        if RUNS['continuous'] not in d.get('checkpoint',''):continue
        records=d.get('records',[])
        if not records:continue
        plays.append({'source':str(p.relative_to(ROOT)),'checkpoint':d['checkpoint'],'steps':d['steps'],
           'end_reason':d['end_reason'],'reward_mean':float(np.mean([r['reward'] for r in records])),
           'box_error_mean':float(np.mean([r['box_position_error_m'] for r in records])),
           'final':records[-1]})
    report['playback']=plays
    (OUT/'log_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    colors={'continuous':'#0077BB','resumed':'#CC3311','v1':'#009988'}
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(4,2,figsize=(13,13),sharex=True)
    panels=[('critic_loss','Critic loss: last minibatch',True),('critic_target_min','Magnitude of negative target minimum',True),
            ('imag_r/action_rate_l2','Magnitude of action-rate penalty mean',True),('policy_grad_norm','Actor gradient norm before clipping',True),
            ('imag_objective','Actor objective J (includes Critic)',False),('imag_return_undisc','Survival-weighted short reward',False),
            ('imag_r/robot_positive','Robot positive reward (batch median / 250 it)',False),('imag_r/box_total','Box reward (batch median / 250 it)',False)]
    for ax,(key,title,log) in zip(axes.flat,panels):
        for label,rows in raw.items():
            x=np.array([r['iteration'] for r in rows]); y=np.array([r['policy'][key] for r in rows])
            if key in ['critic_target_min','imag_r/action_rate_l2']:y=np.maximum(-y,1e-5)
            if log:ax.plot(x,y,color=colors[label],alpha=.75,lw=.65,label=label);ax.set_yscale('log')
            else:
                bins=np.unique(x//250);xx=[];yy=[]
                for b in bins:mask=x//250==b;xx.append(x[mask].mean());yy.append(np.median(y[mask]))
                ax.plot(xx,yy,color=colors[label],lw=1.3,label=label)
        ax.set_title(title);ax.axvline(10000,color='#777777',ls='--',lw=.7);ax.axvline(13844,color='#777777',ls=':',lw=.7)
    axes[0,0].legend();axes[-1,0].set_xlabel('Vector environment iteration');axes[-1,1].set_xlabel('Vector environment iteration')
    fig.tight_layout();fig.savefig(OUT/'figures/update_timeline.png',dpi=450);fig.savefig(OUT/'figures/update_timeline.svg');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for label,name in RUNS.items():
        ts=read(ROOT/'logs'/name/'global_tracking.jsonl');x=[r['iteration'] for r in ts]
        for ax,key in zip(axes.flat,['all/box_position_m_mean','all/root_xy_m_mean','contact_on/box_position_m_mean','contact_off/box_position_m_mean']):
            ax.plot(x,[r[key] for r in ts],color=colors[label],lw=1,label=label);ax.set_title(key);ax.set_ylabel('m')
    axes[0,0].legend();fig.tight_layout();fig.savefig(OUT/'figures/physical_tracking.png',dpi=450);fig.savefig(OUT/'figures/physical_tracking.svg');plt.close(fig)

if __name__=='__main__':main()
