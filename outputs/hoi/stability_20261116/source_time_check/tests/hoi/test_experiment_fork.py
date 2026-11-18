"""State-preserving experiments may not relax the physical/Replay contract."""

import copy
import pytest
import torch

from supermimic.hoi.experiment_fork import validate_fork_config
from supermimic.hoi.training_checkpoint import config_contract
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.stability_config import StabilityCfg,actor_update_lr_factor


def test_named_learning_changes_are_allowed_but_world_count_is_fixed():
    cfg=HOITrainConfig(); source=config_contract(cfg)
    cfg.stability.enabled=True; cfg.stability.critic_loss='huber'
    cfg.coverage.full_start_ratio=.3; cfg.physical_critic.weight=.25
    cfg.policy_trainer.lr=5e-5; cfg.policy_trainer.critic_lr=1e-4
    validate_fork_config(source,config_contract(cfg))
    cfg.env.num_envs+=1
    with pytest.raises(ValueError,match='fixed configuration: env'):
        validate_fork_config(source,config_contract(cfg))


@pytest.mark.parametrize('group,key,value',[
    ('policy_trainer','gamma',.95),('policy_trainer','horizon',24),
    ('wm_trainer','batch_size',7),('schedule','updates_per_env_step',.8)])
def test_changed_learning_semantics_are_not_silently_imported(group,key,value):
    source=config_contract(HOITrainConfig()); target=copy.deepcopy(source)
    target[group][key]=value
    with pytest.raises(ValueError,match='fixed learning contract'):
        validate_fork_config(source,target)


def test_decay_progress_counts_only_new_updates_after_fork():
    cfg=StabilityCfg(enabled=True,actor_update_offset=1784,actor_decay_updates=8000)
    assert actor_update_lr_factor(cfg,1784-cfg.actor_update_offset)==1
    assert actor_update_lr_factor(cfg,9784-cfg.actor_update_offset)==pytest.approx(.1)


def test_coverage_fork_preserves_frames_of_already_recorded_episode_rewards():
    from supermimic.hoi.experiment_fork import reconstruct_reached_frames
    source={'frame':torch.tensor([20,820,0]),'ep_len':torch.tensor([20,5,0])}
    reached=reconstruct_reached_frames(source,torch.zeros(3,840,dtype=torch.long))
    assert reached[0,:20].tolist()==list(range(1,21))
    assert reached[1,:5].tolist()==[816,817,818,819,820]
    assert not reached[1,5:].any() and not reached[2].any()
    source['frame'][0]=19
    with pytest.raises(ValueError,match='episode counters'):
        reconstruct_reached_frames(source,torch.zeros_like(reached))
