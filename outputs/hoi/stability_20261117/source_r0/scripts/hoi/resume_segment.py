"""Resume exactly one immutable experiment, changing only its stop boundary."""

import argparse
from pathlib import Path
import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.train import execute


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--actor-updates', required=True, type=int)
    args = p.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if saved.get('artifact_kind') != 'training state':
        raise ValueError('Segment resume requires a full training state')
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    cfg.resume = args.checkpoint
    cfg.initialize_from = cfg.initialize_anchor_from = None
    cfg.log_root, cfg.run_name = args.output.parent, args.output.name
    cfg.stability.stop_after_actor_updates = args.actor_updates
    cfg.validate()
    execute(cfg)


if __name__ == '__main__':
    main()
