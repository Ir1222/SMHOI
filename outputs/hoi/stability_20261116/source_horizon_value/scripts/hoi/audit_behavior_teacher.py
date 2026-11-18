"""Verify persisted frozen-teacher weights against their pinned source checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.reference import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();records=[]
    for path in args.checkpoints:
        saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        cfg=saved['config']['behavior_anchor'];source=Path(cfg['teacher_checkpoint'])
        if cfg['weight']<=0 or sha256(source)!=cfg['teacher_sha256']:
            raise ValueError('Missing active SHA-bound teacher')
        teacher=torch.load(source,map_location='cpu',weights_only=True,mmap=True)
        before=teacher['models']['policy'];after=saved['models']['behavior_teacher']
        if before.keys()!=after.keys() or not all(torch.equal(v,after[k]) for k,v in before.items()):
            raise ValueError('Saved teacher changed: '+str(path))
        for key,value in saved['identity'].items():
            if key not in ('code_sha256','native_model') and teacher['identity'].get(key)!=value:
                raise ValueError('Saved teacher physical/feature identity differs: '+key)
        records.append(dict(checkpoint=str(path),checkpoint_sha256=sha256(path),artifact_kind=saved['artifact_kind'],
            source_code_sha256=saved['identity']['code_sha256'],optimizer_steps=saved['optimizer_steps'],
            teacher_checkpoint=str(source),teacher_checkpoint_sha256=cfg['teacher_sha256'],
            teacher_tensors=len(after),teacher_tensors_bitwise_unchanged=True,coefficient=cfg['weight'],
            teacher_actor_updates=teacher['optimizer_steps']['actor']))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(dict(physical_steps=0,optimizer_updates=0,records=records,
        scope='Artifact audit only; does not establish physical policy improvement.'),indent=2)+'\n')
    print(json.dumps(dict(checkpoints=len(records),unchanged=True)))


if __name__=='__main__':main()
