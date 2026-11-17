"""Authorized bounded control/candidate queue, gated by full-batch compatibility."""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def validate_preflight(report):
    if report['software_smoke_only'] or report['batch_size'] != 4096:
        raise ValueError('A smoke subset cannot authorize training')
    differences = [report['baseline_repeat_max_parameter_difference'],
                   report['baseline_historical_max_parameter_difference']]
    if any(x is None or not math.isfinite(x) or x < 0 or x > 2e-6 for x in differences):
        raise ValueError('Baseline proposal compatibility gate failed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text()); out = a.manifest.parent
    state = {'status': 'waiting_for_r2e', 'pid': os.getpid(), 'stages': {}, 'automatic_promotion': False}
    env = dict(os.environ, OMP_NUM_THREADS='1', MUJOCO_GL='egl'); env.pop('PYTHONPATH', None)
    def verify_scripts():
        for file, expected in m['scripts'].items():
            if digest(file) != expected:
                raise ValueError('Queued script changed: ' + file)
    def update(status):
        state.update(status=status, updated_unix_time=time.time()); write(out / 'status.json', state)
    def run(command, log):
        with Path(log).open('x') as stream:
            child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid; write(out / 'status.json', state)
            return child.wait()
    def commit(label, paths):
        paths = [str(p) for p in paths if Path(p).exists()]
        subprocess.run(['git', 'add', '--', *paths], check=True)
        subprocess.run(['git', 'commit', '--only', '-m', label, '--', *paths], check=True)
    try:
        verify_scripts(); update('waiting_for_r2e')
        deadline = time.time() + 8 * 3600
        while True:
            dependency = json.loads(Path(m['dependency_status']).read_text())
            if dependency.get('finished_unix_time'):
                free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
                if int(free.strip().splitlines()[0]) >= m['minimum_free_mib']:
                    break
            if time.time() > deadline:
                raise TimeoutError('R2-E/GPU dependency did not release within8h')
            time.sleep(15)
        verify_scripts(); update('full_batch_preflight')
        code = run(m['preflight_command'], out / 'full_batch_preflight.log')
        report_path = Path(m['preflight_output']) / 'report.json'
        if code or not report_path.exists():
            raise RuntimeError('Full-batch preflight failed; training was not started')
        report = json.loads(report_path.read_text())
        validate_preflight(report)
        state['preflight'] = str(report_path); update('preflight_passed')
        commit('Verify full-batch finite-value-bound proposal before training screen', [out / 'status.json', report_path])
        archive = Path(m['checkpoint_archive'])
        archive_metadata = json.loads(archive.with_suffix('.archive.json').read_text())
        with tempfile.TemporaryDirectory(prefix='hoi_finite_bound_screen_') as temporary:
            restored = Path(temporary) / 'c1_full.pt'
            subprocess.run(['zstd', '-q', '-d', str(archive), '-o', str(restored)], check=True)
            if digest(restored) != archive_metadata['sha256']:
                raise ValueError('C1 archive roundtrip hash differs')
            state['source_archive'] = str(archive); state['source_sha256'] = archive_metadata['sha256']
            for label, template in m['stages'].items():
                verify_scripts(); update('training_' + label)
                spec = dict(template, checkpoint=str(restored))
                spec_path = out / (label + '_resolved_spec.json'); write(spec_path, spec)
                code = run([m['python'], '-u', 'scripts/hoi/supervise_candidate.py', '--spec', str(spec_path)], out / (label + '_supervisor.log'))
                destination = Path(spec['output'])
                summary_path = destination / 'summary.json'
                summary = json.loads(summary_path.read_text()) if summary_path.exists() else {'status': 'missing_summary'}
                stage = {'returncode': code, 'summary': summary}
                state['stages'][label] = stage
                final = summary.get('final_checkpoint')
                if code == 0 and final:
                    runner = [m['python'], '-u', 'scripts/hoi/run_source_snapshot.py', '--source', m['source'], '--script', 'scripts/hoi/evaluate_suite.py',
                              '--checkpoint', final, '--starts', '0', '--tracking-metrics', '--value-calibration']
                    extras = [('final_seed2', ['--seed', '2']), ('final_validation00', ['--seed', '0', '--scenario-file', 'docs/hoi/perturbation_scenarios_20261116.json',
                               '--scenario-split', 'validation', '--scenario-ids', 'validation_00'])]
                    stage['extra_evaluations'] = {}
                    for name, options in extras:
                        update('evaluating_' + label + '_' + name)
                        destination_extra = destination / name
                        rc = run(runner + ['--output', str(destination_extra)] + options, out / (label + '_' + name + '.log'))
                        stage['extra_evaluations'][name] = {'returncode': rc, 'path': str(destination_extra / 'evaluation.json')}
                update('finished_' + label)
                ledger = Path('outputs/hoi/stability_20261116/autoresearch.jsonl')
                with ledger.open('a') as f:
                    f.write(json.dumps({'stage': 'finite-bound-screen/' + label, 'summary': str(summary_path),
                                        'decision': 'retain measured comparison; no automatic promotion', 'timestamp': time.time()}) + '\n')
                paths = [out / 'status.json', spec_path, ledger, summary_path]
                paths += list(destination.rglob('evaluation.json'))
                # logs/ is intentionally ignored: archive only small provenance
                # JSONs under the experiment output, never force-add checkpoints.
                metadata = destination / 'run_metadata'
                metadata.mkdir(exist_ok=True)
                for name in ('config.json', 'initialization.json', 'updates.json', 'failure_context.json'):
                    original = Path(spec['run']) / name
                    if original.exists():
                        archived = metadata / name
                        shutil.copy2(original, archived)
                        if digest(original) != digest(archived):
                            raise ValueError('Run metadata archival mismatch: ' + name)
                        paths.append(archived)
                commit('Record bounded finite-value screen: ' + label, paths)
        update('screen_finished_requires_assessment')
        (out / 'REPORT.md').write_text('# V4有限任务价值上界短筛\n\n两支预登记500更新对照及实际停止状态见[status.json](status.json)。每支完整任务与validation00指标已保留；短筛不自动推广为新best，不等同于完整多seed长训验收。若子过程失败，实际exit code和已完成数据同样保留。\n')
        commit('Complete finite-value-bound bounded comparison', [out / 'status.json', out / 'REPORT.md'])
    except BaseException as error:
        state['error'] = repr(error); update('failed_requires_review')
        commit('Record finite-value screen gate or execution failure', [out / 'status.json'])
        raise


if __name__ == '__main__':
    main()
