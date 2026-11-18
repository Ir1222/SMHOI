"""Apply frozen physical scoring to saved trajectories without simulation steps."""

import argparse
import json
from pathlib import Path
import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard
from supermimic.hoi.reference import sha256
from tracking_metrics import tracking_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    original=json.loads(args.evaluation.read_text())
    payload=torch.load(args.evaluation.parent/'trajectories.pt',weights_only=True,map_location='cpu')
    if payload['source_checkpoint_sha256'] != original['checkpoint_sha256']:
        raise ValueError('Trajectory and evaluation identity differ')
    cfg,saved=load_play_source(PlayConfig(Path(original['checkpoint']),args.output/'runtime'))
    if payload['reference_sha256'] != saved['identity']['reference_sha256']:
        raise ValueError('Reference mismatch')
    args.output.mkdir(parents=True,exist_ok=False)
    with SolverGuard() as guard:
        trainer=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,trainer.identity)
            scores=[{'start_frame':episode['start_frame'],**tracking_metrics(trainer,episode,summary)}
                    for episode,summary in zip(payload['episodes'],original['episodes'],strict=True)]
            assert not any(trainer.learning_safety.steps.values())
            result={'evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),
                    'checkpoint_sha256':original['checkpoint_sha256'],
                    'tracking_metrics_sha256':sha256(Path(__file__).with_name('tracking_metrics.py')),
                    'physical_steps':0,'optimizer_updates':0,'episodes':scores}
            (args.output/'tracking.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps(result,allow_nan=False),flush=True)
        finally:
            trainer.close()


if __name__=='__main__':
    main()
