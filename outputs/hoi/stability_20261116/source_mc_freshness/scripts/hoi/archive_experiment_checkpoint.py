"""Losslessly archive this campaign's completed full states after hash verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch


def digest(stream):
    value=hashlib.sha256();size=0
    while chunk:=stream.read(4*1024*1024):value.update(chunk);size+=len(chunk)
    return value.hexdigest(),size


def archive(path,keep_original):
    root=Path(__file__).resolve().parents[2]
    path=path.resolve()
    path.relative_to(root/'logs/hoi_stability_20261116')  # Never archive the user's original best runs.
    if not (path.parent/'updates.json').exists() or 'eval' in path.name:
        raise ValueError('Only completed campaign full-state files may be archived')
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if saved.get('artifact_kind')!='training state' or 'optimizers' not in saved or 'runtime' not in saved:
        raise ValueError('Expected a full recoverable training state')
    metadata={'original_path':str(path),'optimizer_steps':saved['optimizer_steps'],
              'code_sha256':saved['identity']['code_sha256']}
    del saved
    executable=shutil.which('zstd')
    if executable is None:raise RuntimeError('zstd is unavailable')
    target=path.with_suffix('.pt.zst');partial=path.with_suffix('.pt.zst.partial')
    sidecar=path.with_suffix('.pt.archive.json')
    if target.exists() or partial.exists() or sidecar.exists():raise FileExistsError(target)
    with path.open('rb') as stream:expected,size=digest(stream)
    subprocess.run([executable,'-q','-T2','-3',str(path),'-o',str(partial)],check=True)
    decoder=subprocess.Popen([executable,'-q','-d','-c',str(partial)],stdout=subprocess.PIPE)
    actual,decoded_size=digest(decoder.stdout);decoder.stdout.close()
    if decoder.wait() or (actual,decoded_size)!=(expected,size):
        raise ValueError('Archive roundtrip verification failed; original retained')
    with partial.open('rb') as stream:os.fsync(stream.fileno())
    partial.rename(target)
    metadata.update(sha256=expected,original_bytes=size,archive_path=str(target),archive_bytes=target.stat().st_size,
                    roundtrip_verified=True,original_retained=keep_original,
                    restore_command=[executable,'-d','-k',str(target)])
    with sidecar.open('x') as stream:
        stream.write(json.dumps(metadata,indent=2)+'\n');stream.flush();os.fsync(stream.fileno())
    if not keep_original:path.unlink()
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoints',type=Path,nargs='+')
    p.add_argument('--keep-original',action='store_true')
    args=p.parse_args()
    for path in args.checkpoints:archive(path,args.keep_original)
