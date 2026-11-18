"""Run one preregistered native diagnostic after event postprocessing releases GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True, type=Path)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    out = a.manifest.parent
    status = {'status': 'waiting_for_event_postprocessing', 'pid': os.getpid(),
              'manifest': str(a.manifest), 'new_optimizer_updates': 0}
    write(out / 'queue_status.json', status)
    for file, digest in manifest['scripts'].items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
            raise ValueError('Queued script changed: ' + file)
    while True:
        dependency = json.loads(Path(manifest['dependency_status']).read_text())
        if dependency.get('finished_unix_time'):
            # The postprocessor is done; allow its GPU context to close.
            free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
            if int(free.strip().splitlines()[0]) >= manifest['minimum_free_mib']:
                break
        time.sleep(15)
    status.update(status='running', started_unix_time=time.time(), dependency_status=dependency['status'])
    write(out / 'queue_status.json', status)
    env = dict(os.environ, OMP_NUM_THREADS='1', MUJOCO_GL='egl')
    env.pop('PYTHONPATH', None)
    with Path(manifest['log']).open('x') as log:
        result = subprocess.run(manifest['command'], env=env, stdout=log, stderr=subprocess.STDOUT)
    status.update(status='complete' if result.returncode == 0 else 'failed',
                  returncode=result.returncode, finished_unix_time=time.time())
    write(out / 'queue_status.json', status)
    paths = [out / 'queue_status.json']
    report = Path(manifest['output']) / 'report.json'
    if report.exists():
        paths.append(report)
    ledger = Path('outputs/hoi/stability_20261116/autoresearch.jsonl')
    with ledger.open('a') as stream:
        stream.write(json.dumps({'stage': 'R2-D native remaining return', 'status': status['status'],
                                'evidence': str(report), 'decision': 'diagnostic only; no promotion',
                                'timestamp': time.time()}) + '\n')
    paths.append(ledger)
    subprocess.run(['git', 'add', '--', *map(str, paths)], check=True)
    subprocess.run(['git', 'commit', '--only', '-m', 'Record native remaining-return diagnostic after event capture', '--', *map(str, paths)], check=True)


if __name__ == '__main__':
    main()
