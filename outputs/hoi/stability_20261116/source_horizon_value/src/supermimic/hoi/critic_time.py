"""Explicit zero-column migration for a Critic-only finite-horizon feature."""
import copy

import torch

FIRST_WEIGHT = 'mlp.net.0.weight'


def expand_time_weights(source, target):
    """Return a checked new state; preserve all old weights and fixed buffers."""
    if source.keys() != target.keys():
        raise ValueError('Time migration requires identical named Critic tensors')
    result = dict(source)
    for name, expected in target.items():
        old = source[name]
        shape = list(expected.shape)
        if name == FIRST_WEIGHT:
            shape[-1] -= 1
        if list(old.shape) != shape or old.dtype != expected.dtype:
            raise ValueError('Invalid time migration tensor: '+name)
    result[FIRST_WEIGHT] = torch.nn.functional.pad(source[FIRST_WEIGHT], (0, 1))
    return result


def expand_time_optimizer(saved, optimizer, critic):
    """Keep Adam's old moments/step; zero only the newly introduced column."""
    result = copy.deepcopy(saved)
    wanted = dict(critic.named_parameters())[FIRST_WEIGHT]
    found = 0
    for old_group, group in zip(result['param_groups'], optimizer.param_groups, strict=True):
        for index, parameter in zip(old_group['params'], group['params'], strict=True):
            if parameter is not wanted:
                continue
            found += 1
            state = result['state'].get(index, {})
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                if key in state:
                    if state[key].shape != (wanted.shape[0], wanted.shape[1]-1):
                        raise ValueError('Unexpected old Critic Adam time-input shape')
                    state[key] = torch.nn.functional.pad(state[key], (0, 1))
    if found != 1:
        raise ValueError('Critic first weight must occur exactly once in Adam')
    return result


def source_time_flag(saved):
    return saved.get('config', {}).get('stability', {}).get('critic_remaining_time', False)


def introducing_time(saved, cfg):
    old = source_time_flag(saved)
    new = cfg.stability.critic_remaining_time
    if old and not new:
        raise ValueError('Dropping a trained Critic time input is not an allowed migration')
    return new and not old


def value_parameterization_change(saved,cfg):
    old=saved.get('config',{}).get('stability',{}).get('critic_horizon_scale',False)
    new=cfg.stability.critic_horizon_scale
    if old and not new:
        raise ValueError('Dropping trained horizon scaling requires a separate explicit migration')
    if new and not old:
        return {'source':'unscaled value','target':'V=(1-gamma**T)*inherited_raw_network',
                'gamma':cfg.policy_trainer.gamma,'time':'known natural reference horizon',
                'inherited_raw_parameters':True,'value_function_preserved':False}
    return None
