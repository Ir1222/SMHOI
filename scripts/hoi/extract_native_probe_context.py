"""Extract small native history evidence from a verified archive using RAM storage.

Linux memfd avoids a second3.4GB disk copy. No model, original archive, physics or
optimizer mutation. The saved tensors are checked against the executed branch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch

from probe_native_action_response import tensor_sha
from supermimic.hoi.reference import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--branch',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    metadata=json.loads(a.archive.with_suffix('.archive.json').read_text())
    memory={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')}
    if memory['MemAvailable']<metadata['original_bytes']*3:raise RuntimeError('Insufficient spare RAM for verified extraction')
    if a.output.exists():raise FileExistsError(a.output)
    fd=os.memfd_create('smhoi_native_context',flags=os.MFD_CLOEXEC)
    try:
        with os.fdopen(os.dup(fd),'wb') as stream:subprocess.run(['zstd','-q','-d','-c',str(a.archive)],stdout=stream,check=True)
        path=Path(f'/proc/self/fd/{fd}')
        if path.stat().st_size!=metadata['original_bytes'] or sha256(path)!=metadata['sha256']:raise ValueError('Archive original SHA differs')
        saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        branch=torch.load(a.branch,map_location='cpu',weights_only=True,mmap=True)
        recorder=saved['runtime']['recorder']
        for key in ('state','xi','frame','clip','previous_action'):
            if not torch.equal(recorder[key],branch['initial'][key]):raise ValueError('Saved native state differs: '+key)
        history={k:recorder[k].clone() for k in branch['history_sha256']}
        for key,value in history.items():
            if tensor_sha(value)!=branch['history_sha256'][key]:raise ValueError('Saved history differs: '+key)
        payload={'initial':{k:v.clone() for k,v in branch['initial'].items()},'history':history,
            'source_checkpoint_sha256':metadata['sha256'],'branch_sha256':sha256(a.branch),'script_sha256':sha256(Path(__file__)),
            'physical_steps':0,'optimizer_updates':0,'scope':'Verified histories of the same4096 native states used by R2a.'}
        with a.output.open('xb') as f:torch.save(payload,f)
        print(json.dumps({'output':str(a.output),'bytes':a.output.stat().st_size,'history_shapes':{k:list(v.shape) for k,v in history.items()},'new_physical_steps':0}))
    finally:os.close(fd)


if __name__=='__main__':main()
