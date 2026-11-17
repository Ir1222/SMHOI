"""Complete only the preregistered S3 supplementary checks; never promote/train."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
NAME = 's3_c1_frozen_starts_fork_seed0_u500'
SPEC = json.loads((OUT / (NAME + '_spec.json')).read_text())
RUN = Path(SPEC['run'])
RESULT = Path(SPEC['output'])
PYTHON = str(ROOT / '.venv/bin/python')
ENV = dict(os.environ, OMP_NUM_THREADS='1', MUJOCO_GL='egl')
ENV.pop('PYTHONPATH', None)


def execute(command, log):
    with (OUT / 'autoresearch.jsonl').open('a') as stream:
        stream.write(json.dumps({'event': 's3_postcheck_command', 'wall_time': time.time(),
                                 'command': command}) + '\n')
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=ENV, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=1200)


def main():
    deadline = time.monotonic() + 9000
    summary_path = RESULT / 'summary.json'
    while not summary_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Supervisor has not published an outcome; no assumed success')
        time.sleep(10)
    summary = json.loads(summary_path.read_text())
    # The supervisor can flag regression at the final snapshot after all500
    # updates already finished. Failed quality still needs the declared audit.
    if (summary.get('additional_actor_updates') != SPEC['actor_updates']
            or not summary.get('final_checkpoint')):
        (OUT / 'S3_POSTCHECK_COMPLETION.json').write_text(json.dumps({
            'status': 'skipped_noncomplete_training', 'training': summary,
            'automatic_promotion': False}, indent=2) + '\n')
        return
    actor = summary['optimizer_updates']['actor']
    reports = [RESULT / f'actor_{actor:07d}_seed{s}/evaluation.json' for s in (0, 1)]
    supplement = any(json.loads(p.read_text())['episodes'][0]['task_success'] for p in reports)
    if supplement:
        checkpoint = RUN / f'hoi_eval_actor_{actor:07d}.pt'
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        runner = [PYTHON, 'scripts/hoi/run_source_snapshot.py', '--source', SPEC['source'],
                  '--script', 'scripts/hoi/evaluate_suite.py', '--checkpoint', str(checkpoint),
                  '--starts', '0', '--tracking-metrics', '--value-calibration']
        for label, seed, extra in (
            ('s3_c1_frozen_starts_fork_u500_eval_seed2', 2, []),
            ('s3_c1_frozen_starts_fork_u500_validation_00', 0,
             ['--scenario-file', 'docs/hoi/perturbation_scenarios_20261116.json',
              '--scenario-split', 'validation', '--scenario-ids', 'validation_00'])):
            target = OUT / label
            execute(runner + ['--output', str(target), '--seed', str(seed)] + extra,
                    OUT / (label + '.log'))
            reports.append(target / 'evaluation.json')
    for script, label in [('analyze_value_calibration.py', 'calibration'),
                          ('assess_tracking_nonregression.py', 'secondary')]:
        execute([PYTHON, 'scripts/hoi/' + script, '--evaluations', *map(str, reports),
                 '--output', str(OUT / ('s3_final_' + label + '.json'))],
                OUT / ('s3_final_' + label + '.log'))
    execute([PYTHON, 'scripts/hoi/summarize_stability_screen.py'], OUT / 's3_summary.log')
    final = Path(summary['final_checkpoint'])
    execute([PYTHON, 'scripts/hoi/archive_experiment_checkpoint.py', str(final)],
            OUT / 's3_final_archive.log')
    completion = {'status': 'complete', 'supplement_rule_triggered': supplement,
                  'evaluations': list(map(str, reports)), 'training': summary,
                  'full_state_archive': json.loads(final.with_suffix('.pt.archive.json').read_text()),
                  'automatic_promotion': False,
                  'scope': '500-update single-seed fork; not full-train or long-run evidence.'}
    (OUT / 'S3_POSTCHECK_COMPLETION.json').write_text(json.dumps(completion, indent=2) + '\n')
    print(json.dumps(completion), flush=True)


if __name__ == '__main__':
    main()
