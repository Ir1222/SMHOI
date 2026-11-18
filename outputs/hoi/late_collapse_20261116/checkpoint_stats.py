"""Inspect saved tensors on CPU; no models or optimizer steps are constructed."""
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
torch.set_num_threads(1)

def describe(x):
    x=x.detach().double().flatten()
    return {'mean':float(x.mean()),'median':float(x.median()),'p99':float(x.quantile(.99)),
            'min':float(x.min()),'max':float(x.max())} if x.numel() else None

def main():
    results=[]
    for it in [5000,10000,15000,19600]:
        p=ROOT/f'logs/hoi_refined_anchor_v2_6h_continuous/hoi_{it:07d}.pt'
        d=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        r=d['runtime']['replay'];f=d['runtime']['replay_fields'];sam=d['runtime']['sampler']
        valid=r['valid'] & f['transition_valid']; frames=r['frame'][valid];age=f['episode_step'][valid]
        resets=frames-age
        b=sam['bin_return'];mem=sam['bin_memory'];hard=torch.softmax(-25*b/18,dim=0)
        next_mem=.99*mem+.01*hard;prob=.5/len(b)+.4*hard+.1*next_mem/next_mem.sum()
        phases={}
        for name,(lo,hi) in {'pre':(0,259),'carry':(260,489),'place':(490,549),'release':(550,619),'tail':(620,839)}.items():
            mask=(frames>=lo)&(frames<=hi)
            phases[name]={'rows':int(mask.sum()),'fraction':float(mask.float().mean()),
                'episode_age':describe(age[mask]),'reset_frame':describe(resets[mask]),
                'started_before_pick_frame260_fraction':float((resets[mask]<260).float().mean()),
                'started_exact_frame0_fraction':float((resets[mask]==0).float().mean())}
        weights={}
        for k,s in d['models'].items():
            weights[k]={'l2':sum(float(x.double().square().sum()) for x in s.values() if x.is_floating_point())**.5,
                'absmax':max(float(x.abs().max()) for x in s.values() if x.is_floating_point())}
        opts={}
        for k,opt in d['optimizers'].items():
            entries=list(opt['state'].values());n=sum(e['exp_avg_sq'].numel() for e in entries)
            opts[k]={'second_moment_mean':sum(float(e['exp_avg_sq'].double().sum()) for e in entries)/n,
                     'second_moment_max':max(float(e['exp_avg_sq'].max()) for e in entries)}
        row={'iteration':it,'counters':d['counters'],'optimizer_steps':d['optimizer_steps'],
             'sampler_bins':[{'bin':j,'start_frame':50*j,'return':float(b[j]),'next_reset_probability':float(prob[j])} for j in range(len(b))],
             'phase_replay':phases,'physical_clean_action_abs':describe(r['a'][valid][::16].abs()),
             'weights':weights,'optimizer_moments':opts}
        results.append(row);print(json.dumps(row),flush=True)
        del d
    (OUT/'checkpoint_statistics.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
