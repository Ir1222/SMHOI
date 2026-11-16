"""Phase-aligned physical rollout and value diagnostics on saved trajectories."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
PHASES={'pre':(0,259),'carry':(260,489),'place':(490,549),'release':(550,619),'tail':(620,839)}

def summary(x):return {'mean':float(np.mean(x)),'max':float(np.max(x)),'p90':float(np.quantile(x,.9))}

def yaw(q):
    w,x,y,z=q.T
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

def main():
    ref=np.load(ROOT/'outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz',allow_pickle=False)
    pelvis=ref['body_names'].tolist().index('pelvis');all_results=[];records={}
    for p in sorted(OUT.glob('eval_*_seed0/evaluation.json')):
        ev=json.loads(p.read_text());it=int(Path(ev['checkpoint']).stem.split('_')[-1]);payload=torch.load(p.parent/'trajectories.pt',map_location='cpu',weights_only=True)
        for episode,measured in zip(payload['episodes'],ev['episodes']):
            rows=episode['transitions'];start=episode['start_frame'];frames=np.arange(start,start+len(rows))
            reached=torch.stack([r['next_state'] for r in rows]).numpy()
            rewards=np.array([float(r['reward']) for r in rows]);values=np.array([float(r['critic_value_start']) for r in rows])
            ret=np.zeros_like(rewards);acc=0.
            for i in range(len(rows)-1,-1,-1):acc=rewards[i]+.99*acc;ret[i]=acc
            upper=.18*(1-.99**(839-frames))/.01
            rootxy=np.linalg.norm(reached[:,:2]-ref['body_pos_w'][frames+1,pelvis,:2],axis=-1)
            dyaw=yaw(reached[:,3:7])-yaw(ref['body_quat_w'][frames+1,pelvis]);dyaw=np.abs(np.arctan2(np.sin(dyaw),np.cos(dyaw)))
            # ReferenceClip publishes object positions through object_pos; see archive keys.
            object_key=next(k for k in ['object_pos','object_pos_w','obj_pos','obj_pos_w'] if k in ref.files)
            boxref=ref[object_key][frames+1]
            if boxref.ndim==3:boxref=boxref[:,0]
            boxerr=np.linalg.norm(reached[:,71:74]-boxref,axis=-1)
            columns={'root_xy_m':rootxy,'root_yaw_rad':dyaw,'box_position_m':boxerr,'reward':rewards,'value':values,'physical_return':ret,'value_error':values-ret}
            phases={}
            for name,(lo,hi) in PHASES.items():
                mask=(frames+1>=lo)&(frames+1<=hi)
                if mask.any():phases[name]={k:summary(v[mask]) for k,v in columns.items()}
            result={'iteration':it,'start_frame':start,'source':str(p.relative_to(ROOT)),'steps':len(rows),'end_reason':measured['end_reason'],
                'mean_reward':float(rewards.mean()),'mean_box_error_m':float(boxerr.mean()),'final_box_error_m':float(boxerr[-1]),
                'final_box_position':reached[-1,71:74].tolist(),'mean_root_xy_error_m':float(rootxy.mean()),
                'critic_calibration':measured['critic_physical_return_calibration'],
                'critic_finite_horizon_bound_violations':int((values>upper+1e-5).sum()),
                'last_value':float(values[-1]),'last_return':float(ret[-1]),
                'phase':phases,'wm_errors':next(x for x in ev['prediction_own_new_trajectories'] if x['start_frame']==start)}
            all_results.append(result)
            if start==0:records[it]={'frame':frames+1,**columns}
            print(json.dumps({k:v for k,v in result.items() if k not in ['phase','wm_errors']},allow_nan=False),flush=True)
    (OUT/'evaluation_summary.json').write_text(json.dumps(all_results,indent=2,allow_nan=False)+'\n')
    colors=['#0077BB','#009988','#EE7733','#CC3311'];fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    for color,(it,r) in zip(colors,sorted(records.items())):
        for ax,key in zip(axes,['box_position_m','root_xy_m','value_error']):ax.plot(r['frame'],r[key],color=color,label=str(it),lw=1.1)
    for ax,name in zip(axes,['Box position error (m)','Robot root XY error (m)','Critic value minus measured return']):
        ax.set_ylabel(name);ax.grid(alpha=.2)
        for frame in [260,490,550,620]:ax.axvline(frame,color='#777777',ls=':',lw=.7)
    axes[0].legend(title='Checkpoint');axes[-1].set_xlabel('Reference reached frame');fig.tight_layout()
    fig.savefig(OUT/'figures/physical_evaluation.png',dpi=450);fig.savefig(OUT/'figures/physical_evaluation.svg');plt.close(fig)

if __name__=='__main__':main()
