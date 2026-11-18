"""Explicit noisy-Actor diagnostic metadata; ordinary evaluation stays noise-free."""
import math
from pathlib import Path

from supermimic.hoi.reference import sha256


def validate_noise_probe(args):
    std=args.diagnostic_action_noise_std
    if std is None:
        return
    if not math.isfinite(std) or not 0<std<=1:
        raise ValueError('Diagnostic action noise must be finite and in (0,1]')
    if (args.dataset_role!='evaluation' or args.value_calibration or args.scenario_file
            or args.teacher_checkpoint):
        raise ValueError('Noise probe requires isolated evaluation without value calibration, scenarios or teacher blend')


def configure_noise_probe(train,saved,std):
    if std is None:
        return None
    if not math.isfinite(std) or not 0<std<=1:
        raise ValueError('Diagnostic action noise must be finite and in (0,1]')
    train.env.action_noise_std=std
    return {'kind':'evaluation-only Gaussian action noise; not nominal Actor validation',
            'protocol':'fixed-start-action-noise-probe-v1','action_noise_std':std,
            'original_training_action_noise_std':saved['config']['env']['action_noise_std'],
            'formula':'native executed raw action = clean Actor action + std * randn_like(action)',
            'helper_sha256':sha256(Path(__file__)),'automatic_promotion':False}
