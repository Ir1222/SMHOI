"""Compare initial full-state bytes and bounded GPU learning against repeat noise."""
import argparse
import json
from pathlib import Path

import torch


def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        result=[]
        for key in sorted(a.keys()|b.keys()):
            path=prefix+'/'+str(key)
            if key not in a or key not in b: result.append(path+' (missing)')
            else: result.extend(differences(a[key],b[key],path))
        return result
    return [] if a==b else [prefix]


def tensor_stats(a,b):
    if a.keys()!=b.keys(): raise ValueError('Tensor key mismatch')
    squared=norm=0.; maximum=0.; count=0; unequal=0
    for key in a:
        x,y=a[key].double(),b[key].double()
        if x.shape!=y.shape: raise ValueError('Tensor shape mismatch: '+key)
        delta=x-y
        squared+=float(delta.square().sum()); norm+=float(x.square().sum())
        maximum=max(maximum,float(delta.abs().max())); count+=x.numel(); unequal+=int((x!=y).sum())
    return {'elements':count,'unequal_elements':unequal,'max_absolute_difference':maximum,
            'rmse':(squared/max(1,count))**.5,'relative_l2':(squared/max(1e-30,norm))**.5}


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
    args=p.parse_args();root=args.directory
    base_name='old_repeat0'
    base=json.loads((root/base_name/'initial_fingerprints.json').read_text())
    saved=torch.load(root/base_name/'boundary_models.pt',map_location='cpu',weights_only=True,mmap=True)
    result={'protocol':'bounded-continuation-compatibility-v1','reference':base_name,'comparisons':[],
            'scope':'Short GPU audit, not long-run physical equivalence or policy efficacy. Original-repeat differences measure local runtime nondeterminism.'}
    for name in ('old_repeat1','fork_original','fork_transaction'):
        other=json.loads((root/name/'initial_fingerprints.json').read_text())
        candidate=torch.load(root/name/'boundary_models.pt',map_location='cpu',weights_only=True,mmap=True)
        record={'name':name,'initial_differences':{key:differences(base[key],other[key])
            for key in ('runtime','models','optimizers','rng','optimizer_steps')},
            'final_optimizer_steps':candidate['optimizer_steps'],'final_iteration':candidate['iteration'],
            'models':{key:tensor_stats(saved['models'][key],candidate['models'][key]) for key in ('wm','policy','critic')}}
        if candidate['optimizer_steps']!=saved['optimizer_steps'] or candidate['iteration']!=saved['iteration']:
            raise ValueError('Bounded update budgets differ')
        left=[json.loads(s) for s in (root/base_name/'learning.jsonl').read_text().splitlines()]
        right=[json.loads(s) for s in (root/name/'learning.jsonl').read_text().splitlines()]
        record['learning_metric_max_absolute_difference']={}
        for section,keys in (('wm',('loss',)),('policy',('imag_objective','imag_return_undisc','policy_grad_norm'))):
            for key in keys:
                record['learning_metric_max_absolute_difference'][section+'/'+key]=max(
                    abs(a[section][key]-b[section][key]) for a,b in zip(left,right,strict=True))
        result['comparisons'].append(record)
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
