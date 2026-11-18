"""Recompute diagnostic summaries from saved native branches, with no simulation."""
import argparse
import json
from pathlib import Path

import torch

from probe_actor_update_response import SCALES,summarize_branch
from supermimic.hoi.reference import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    source=a.directory/'update_response.json'
    result=json.loads(source.read_text())
    payload=torch.load(a.directory/'baseline_evaluation.pt',map_location='cpu',weights_only=True,mmap=True)
    gamma=payload['config']['policy_trainer']['gamma']
    branches={k:torch.load(a.directory/(k+'_branch.pt'),map_location='cpu',weights_only=True) for k in SCALES}
    result['branches']={k:summarize_branch(v,branches['baseline'],gamma) for k,v in branches.items()}
    result['summary_recomputation']={'original_report_sha256':sha256(source),'script_sha256':sha256(Path(__file__)),
        'summary_function_source_sha256':sha256(Path(__file__).with_name('probe_actor_update_response.py')),
        'branch_sha256':{k:sha256(a.directory/(k+'_branch.pt')) for k in branches},
        'new_physical_steps':0,'new_optimizer_steps':0,
        'reason':'Production bilateral intent is a per-world vector; preserve its world dimension. Original report retained for audit.'}
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'output':str(a.output),'physical_steps':0,'optimizer_steps':0}))


if __name__=='__main__':main()
