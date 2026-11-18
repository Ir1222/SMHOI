"""Optional slow value targets; input Jacobians remain live for Actor BPTT."""

from contextlib import contextmanager
import copy

import torch


def install_target_critic(owner):
    if owner.cfg.stability.target_critic_tau is None:
        return
    owner.target_critic=copy.deepcopy(owner.critic).eval().requires_grad_(False)
    owner.target_critic_steps=torch.zeros((),device=owner.device,dtype=torch.long)
    owner.policy_trainer.target_critic=owner.target_critic


@contextmanager
def bootstrap_network(trainer, *, actor):
    target=getattr(trainer,'target_critic',None)
    stability=getattr(trainer,'stability',None)
    use_target=target is not None and (not actor or stability.actor_use_target_critic)
    if not use_target:
        yield
        return
    online=trainer.critic
    trainer.critic=target
    try:
        yield
    finally:
        trainer.critic=online


@torch.no_grad()
def advance_target(owner):
    target=getattr(owner,'target_critic',None)
    if target is None:
        return
    tau=owner.cfg.stability.target_critic_tau
    online_parameters=dict(owner.critic.named_parameters())
    for name,value in target.named_parameters():
        value.lerp_(online_parameters[name],tau)
    # All current Critic buffers are fixed feature normalizers. Copy exactly.
    online_buffers=dict(owner.critic.named_buffers())
    for name,value in target.named_buffers():
        value.copy_(online_buffers[name])
    owner.target_critic_steps.add_(1)
