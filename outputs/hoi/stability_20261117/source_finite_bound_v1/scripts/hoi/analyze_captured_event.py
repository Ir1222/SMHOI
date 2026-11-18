"""Describe an observed event, without inventing the missing historical batch."""
import argparse
import json
from pathlib import Path
import torch
from supermimic.hoi.reference import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--local',type=Path,required=True);p.add_argument('--boundary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    x=torch.load(a.local,map_location='cpu',weights_only=True,mmap=True)
    report={'local':str(a.local),'local_sha256':sha256(a.local),'boundary':str(a.boundary),
            'boundary_sha256':sha256(a.boundary),'iteration':x['iteration'],'stage':x['stage'],
            'historical_13844_reproduction_claim':False,'new_physical_steps':0,'new_optimizer_steps':0}
    ro=x.get('rollout');y=x.get('target')
    if ro is None or y is None:
        report['status']='partial nonfinite event; inspect full boundary and error';report['error']=x['error']
    else:
        valid=ro.get('valid',torch.ones_like(ro['rewards'],dtype=torch.bool));coord=valid.nonzero()
        assert len(coord)==len(y)
        finite=torch.isfinite(y);offender=int(torch.where(finite,y.abs(),torch.full_like(y,float('inf'))).argmax());step,branch=coord[offender].tolist()
        extreme=~finite | (y.abs()>x['config']['stability']['target_alert_abs']);survival=ro['survival'][:-1][valid]
        report.update(status='captured',target_min=float(y[finite].min()),target_max=float(y[finite].max()),
                      extreme_samples=int(extreme.sum()),samples=len(y),offender={'target':float(y[offender]),'time_index':step,'branch':branch,
                      'frame':int(x['start']['local_frame'][branch]),'env_id':int(x['start']['env_id'][branch]),
                      'episode_id':int(x['start']['episode_id'][branch])},
                      extreme_survival={'min':float(survival[extreme].min()),'max':float(survival[extreme].max()),
                                        'fraction_below_0_01':float((survival[extreme]<.01).float().mean())})
        checkpoint=torch.load(a.boundary,map_location='cpu',weights_only=True,mmap=True)
        replay=checkpoint['runtime']['replay'];s=replay['s'][replay['valid']];lo,hi=s.amin(0),s.amax(0);del s
        states=ro['states'][:,branch];prev=x['start']['prev_action'][branch];rows=[]
        terms=x['rollout_diagnostics']['terms'];names=x['reward_term_names']
        values=x['critic_data']['values'];targets=x['critic_data']['targets']
        for t in range(len(ro['rewards'])):
            state=states[t+1];action=ro['actions'][t,branch]
            rows.append({'imagined_step':t+1,'reference_reached_frame':int(x['start']['local_frame'][branch])+t+1,
                         'valid':bool(valid[t,branch]),'dhat':float(ro['dhat'][t+1,branch]),
                         'survival_before':float(ro['survival'][t,branch]),'survival_after':float(ro['survival'][t+1,branch]),
                         'reward':float(ro['rewards'][t,branch]),'action_l2':float(action.norm()),'action_delta_l2':float((action-prev).norm()),
                         'reached_state_components_outside_replay_minmax':((state<lo)|(state>hi)).nonzero().flatten().tolist(),
                         'reward_terms':{name:float(terms[t,branch,i]) for i,name in enumerate(names)},
                         'value':float(values[t,branch]),'td_target':float(targets[t,branch])})
            prev=action
        report['offender_chain']=rows
        report['replay_minmax_scope']='All valid retained Replay states at pre-WM boundary; out-of-range is a clue, not a physical invalidity certificate.'
    a.output.write_text(json.dumps(report,indent=2,allow_nan=True)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='offender_chain'},indent=2))
if __name__=='__main__':main()
