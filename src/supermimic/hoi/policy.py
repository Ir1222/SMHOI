"""HOI Actor B / Critic B+ with an opt-in current-anchor feedback path.

Original Policy/Critic classes and defaults are unchanged. Only this opt-in
schema exposes Object feedback; no contact/force tensors enter either network.
"""

import math

import torch
from torch import nn

from supermimic.hoi.policy_features import (
    SCHEMA,
    assemble_critic_input,
    feature_schema,
    object_scale,
    width,
)
from supermimic.policy.nets import MotionEncoder, PolicyCfg, _goal_scale_vector, _obs_scale_vector
from supermimic.world_model.dynamics import MLP


class HOIActor(nn.Module):
    schema = SCHEMA

    def __init__(self, anchor_obs=False):
        super().__init__()
        self.anchor_obs = anchor_obs
        self.schema = feature_schema(anchor_obs)["schema"]
        self.robot_goal_dim = 680 + 9 * int(anchor_obs)
        # Current drift bypasses the reference-motion tanh bottleneck. The
        # trained legacy encoder can saturate, making new input columns inert.
        robot_cfg = PolicyCfg()
        self.robot_encoder = MotionEncoder(robot_cfg)
        self.object_history_encoder = MLP(150, (128,), 64)
        self.object_goal_encoder = MLP(150, (128, 64), 32)
        self.decoder = MLP(
            1058 + 9 * int(anchor_obs), robot_cfg.decoder_hidden, 29, last_gain=robot_cfg.decoder_last_gain
        )
        self.register_buffer("robot_history_scale", _obs_scale_vector(robot_cfg))
        self.register_buffer("object_history_scale", object_scale(history=True))
        self.register_buffer("object_goal_scale", object_scale(future=True))

    def decoder_input(self, observation, goal):
        width(observation, 1080)
        width(goal, self.robot_goal_dim + 150)
        if observation.shape[:-1] != goal.shape[:-1]:
            raise ValueError("Actor observations/goals must align")
        inputs = (
            self.robot_encoder(goal[..., :680]),
            observation[..., :930] * self.robot_history_scale,
            self.object_history_encoder(observation[..., 930:] * self.object_history_scale),
            torch.tanh(self.object_goal_encoder(goal[..., self.robot_goal_dim:] * self.object_goal_scale)),
        )
        if self.anchor_obs:
            inputs = (*inputs, goal[..., 680:689])  # original unit anchor scale
        return torch.cat(inputs, -1)

    def forward(self, observation, goal):
        return self.decoder(self.decoder_input(observation, goal))

    def metadata(self):
        return {
            "features": feature_schema(self.anchor_obs),
            "robot_encoder": [680, 2048, 1024, 512, 256, 32],
            "object_history_encoder": [150, 128, 64],
            "object_goal_encoder": [150, 128, 64, 32],
            "decoder": [self.decoder.net[0].in_features, 2048, 1024, 512, 256, 29],
            "activation": "SiLU hidden; tanh goal latents; linear history embedding/action",
            "decoder_last_gain": 0.01,
        }


class HOICritic(nn.Module):
    schema = SCHEMA

    def __init__(self, anchor_obs=False, remaining_time=False, *, value_scale_gamma=None, reference_transitions=None):
        super().__init__()
        self.anchor_obs = anchor_obs
        self.remaining_time = remaining_time
        if value_scale_gamma is not None:
            if (not remaining_time or not math.isfinite(value_scale_gamma) or not 0<value_scale_gamma<1
                    or not isinstance(reference_transitions,int) or reference_transitions<1):
                raise ValueError('Horizon scaling requires time, gamma in (0,1), and positive reference transitions')
        elif reference_transitions is not None:
            raise ValueError('Reference transitions require an explicit value scale gamma')
        self.value_scale_gamma=value_scale_gamma
        self.reference_transitions=reference_transitions
        self.value_scale_log_discount=None if value_scale_gamma is None else math.log(value_scale_gamma)*reference_transitions
        self.schema = feature_schema(anchor_obs, remaining_time)["schema"]
        robot_goal_dim = 680 + 9 * int(anchor_obs)
        self.mlp = MLP(1015 + 9 * int(anchor_obs), (256, 128), 1)
        if remaining_time:
            # Preserve default initialization and RNG consumption exactly. The new
            # column starts at zero and acquires its own supervised gradient.
            first = self.mlp.net[0]
            first.weight = nn.Parameter(torch.nn.functional.pad(first.weight.detach(), (0, 1)))
            first.in_features += 1
        self.register_buffer("robot_goal_scale", _goal_scale_vector(PolicyCfg(), robot_goal_dim))
        self.register_buffer("object_goal_scale", object_scale(future=True))
        self.register_buffer("object_error_scale", object_scale())

    def input_tensor(self, features, goals, xi_norm, root_error):
        width(features, 148 + int(self.remaining_time))
        assembled = assemble_critic_input(
            features[..., :148],
            goals,
            xi_norm,
            root_error,
            error_scale=self.object_error_scale,
            robot_goal_scale=self.robot_goal_scale,
            object_goal_scale=self.object_goal_scale,
        )
        return torch.cat((assembled, features[..., 148:149]), -1) if self.remaining_time else assembled

    def forward(self, features, goals, xi_norm, root_error):
        raw=self.mlp(self.input_tensor(features, goals, xi_norm, root_error)).squeeze(-1)
        if self.value_scale_gamma is None:
            return raw
        # Time is a validated known reference feature, never a predicted failure
        # time. All physical/imagined/MC/EMA calls use this same value definition.
        factor=-torch.expm1(features[...,148]*self.value_scale_log_discount)
        return factor*raw

    def metadata(self):
        result = {
            "features": feature_schema(self.anchor_obs, self.remaining_time),
            "mlp": [self.mlp.net[0].in_features, 256, 128, 1],
            "activation": "SiLU hidden; linear scalar value",
            "actor_weight_sharing": False,
        }
        if self.value_scale_gamma is not None:
            result['activation']='SiLU hidden; linear raw scalar multiplied by 1-gamma**T'
            result['value_parameterization']={'formula':'V=(1-gamma**T)*U_theta',
                'gamma':self.value_scale_gamma,'reference_transitions':self.reference_transitions,
                'T':'normalized_remaining_time * reference_transitions','raw_output':'unconstrained'}
        return result
