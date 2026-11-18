"""Select a content-verified matching source snapshot before policy playback."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch


def source_hash(root):
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted((root/'src/supermimic').rglob('*.py'))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def find_source(root,expected):
    if source_hash(root)==expected:
        return root
    archive=root/'outputs/hoi/stability_20261116'
    candidates=[]
    baseline=archive/'baseline_source'
    if baseline.is_dir():
        candidates.append(baseline)
    for manifest in sorted(archive.glob('source_*/source_manifest.json')):
        if json.loads(manifest.read_text()).get('code_sha256')==expected:
            candidates.append(manifest.parent)
    for candidate in candidates:
        if source_hash(candidate)==expected:
            return candidate
    raise ValueError('No verified source snapshot matches checkpoint code '+expected)


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--ckpt',type=Path,required=True)
    parser.add_argument('--resolve-only',action='store_true')
    args,_=parser.parse_known_args()
    root=Path(__file__).resolve().parents[2]
    saved=torch.load(args.ckpt,map_location='cpu',weights_only=True,mmap=True)
    expected=saved.get('identity',{}).get('code_sha256')
    if not isinstance(expected,str) or len(expected)!=64:
        raise ValueError('Checkpoint has no source identity')
    source=find_source(root,expected)
    print(json.dumps({'verified_play_source':str(source),'code_sha256':expected}),flush=True)
    if args.resolve_only:
        return
    command=[sys.executable,str(root/'scripts/hoi/run_source_snapshot.py'),'--source',str(source),
             '--module','supermimic.hoi.play',*sys.argv[1:]]
    os.execv(sys.executable,command)


if __name__=='__main__':
    main()
