"""Explicit evaluation-only blends; never change or export a trained Actor."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256


def blend_actions(student, teacher, fraction, columns):
    result = student.clone()
    result[..., columns] += fraction * (teacher[..., columns] - student[..., columns])
    return result


def install_teacher_blend(trainer, path, fraction, joints):
    if not 0 < fraction <= 1 or joints not in ('all', 'left_arm'):
        raise ValueError('Invalid evaluation teacher blend')
    _, saved = load_play_source(PlayConfig(path, trainer.log_dir/'unused_teacher_runtime'))
    validate_play_identity(saved, trainer.identity)
    if saved['config']['reward'] != asdict(trainer.cfg.reward):
        raise ValueError('Teacher reward contract differs')
    teacher = deepcopy(trainer.policy).requires_grad_(False).eval()
    teacher.load_state_dict(saved['models']['policy'], strict=True)
    names = tuple(trainer.recorder.io.joint_names)
    left = [i for i, name in enumerate(names) if name.startswith('left_') and
            any(k in name for k in ('shoulder', 'elbow', 'wrist'))]
    if len(left) != 7:
        raise ValueError('Expected seven named left-arm joints')
    columns = left if joints == 'left_arm' else list(range(29))
    original = trainer.act

    @torch.no_grad()
    def act(observation):
        return blend_actions(original(observation), teacher(observation['policy'], observation['goal']), fraction, columns)

    trainer.act = act
    return dict(kind='evaluation-only action blend; not a trained single Actor',
                teacher_checkpoint=str(Path(path).resolve()), teacher_sha256=sha256(path),
                teacher_actor_updates=saved['optimizer_steps']['actor'], teacher_fraction=fraction,
                joints=[names[i] for i in columns], helper_sha256=sha256(Path(__file__)),
                formula='student + fraction*(teacher-student) on specified joints at the same current observation',
                automatic_promotion=False)
