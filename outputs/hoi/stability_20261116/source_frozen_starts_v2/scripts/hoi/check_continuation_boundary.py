"""Bounded GPU continuation audit; stores diagnostic models, never resume artifacts.

Run under the specified immutable source. The original strict resume configuration
is preserved; only a stop predicate and diagnostic-only save destination are added.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi import training_checkpoint as checkpoint
from supermimic.hoi.training_safety import SolverGuard
from supermimic.hoi.train import graceful_stop


def digest_tensor(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'sha256': hashlib.sha256(array.tobytes()).hexdigest()}


def tensor_fingerprints(groups):
    return {group: {name: digest_tensor(value) for name, value in tensors.items()}
            for group, tensors in groups.items()}


def tree_fingerprints(value):
    if isinstance(value, torch.Tensor): return digest_tensor(value)
    if isinstance(value, dict): return {str(k): tree_fingerprints(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [tree_fingerprints(v) for v in value]
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('strict_resume', 'fork_original', 'fork_transaction'), required=True)
    p.add_argument('--actor-updates', type=int, default=5)
    args = p.parse_args()
    if not 1 <= args.actor_updates <= 20: p.error('Audit budget must be 1..20 new Actor updates')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    cfg.log_root, cfg.run_name = args.output.parent, args.output.name
    inherited = saved['optimizer_steps']['actor']
    if args.mode == 'strict_resume':
        cfg.resume = args.checkpoint
    else:
        cfg.resume = None; cfg.fork_from = args.checkpoint
        cfg.stability.actor_update_offset = inherited
        cfg.stability.enabled = args.mode == 'fork_transaction'
        cfg.stability.critic_survival_weight = False
        cfg.stability.critic_loss = 'mse'
    cfg.validate()
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            before = tensor_fingerprints(checkpoint.runtime_tensors(trainer))
            model_before = tensor_fingerprints({k: getattr(trainer, k).state_dict() for k in ('wm','policy','critic')})
            (args.output/'initial_fingerprints.json').write_text(json.dumps({
                'runtime': before, 'models': model_before,
                'rng': tree_fingerprints(checkpoint.rng_state()),
                'optimizers': tree_fingerprints({k:o.state_dict() for k,o in checkpoint.optimizers(trainer).items()}),
                'optimizer_steps': dict(trainer.learning_safety.steps),
                'source_code_sha256': saved['identity']['code_sha256'],
                'active_code_sha256': trainer.identity['code_sha256'], 'mode': args.mode,
                'requested_additional_actor_updates': args.actor_updates,
                'scope': 'Exact tensor-byte fingerprints after strict restore/fork, before the first resumed environment reset/step.'}, indent=2)+'\n')
            original_stop = trainer.stop_requested
            trainer.stop_requested = lambda: original_stop() or trainer.learning_safety.steps['actor'] >= inherited+args.actor_updates
            final_path = args.output/'boundary_models.pt'
            def diagnostic_save(*_args, **_kwargs):
                if final_path.exists(): return
                # Do not spend several GiB on identical Replay/native state in this
                # short compatibility audit; this explicitly cannot be resumed.
                state = {'artifact_kind': 'continuation diagnostic; not resumable',
                    'models': checkpoint.cpu_tree({k: getattr(trainer,k).state_dict() for k in ('wm','policy','critic')}),
                    'optimizers': checkpoint.cpu_tree({k: o.state_dict() for k,o in checkpoint.optimizers(trainer).items()}),
                    'rng': checkpoint.rng_state(), 'optimizer_steps': dict(trainer.learning_safety.steps),
                    'iteration': trainer.iteration, 'config': checkpoint.config_contract(cfg),
                    'identity': trainer.identity}
                with final_path.open('xb') as stream: torch.save(state, stream)
            trainer.save = diagnostic_save
            with graceful_stop(trainer): trainer.run()
            if trainer.learning_safety.steps['actor'] != inherited+args.actor_updates:
                raise RuntimeError('Audit update budget not completed')
            result = {'mode': args.mode, 'optimizer_steps': dict(trainer.learning_safety.steps),
                      'iteration': trainer.iteration, 'diagnostic_checkpoint': str(final_path),
                      'resumable': False, 'new_actor_updates': args.actor_updates}
            (args.output/'audit_summary.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result),flush=True)
        finally: trainer.close()


if __name__ == '__main__':
    main()
