"""Anchor feedback, physical/imagination parity, and exact-function transfer."""

import copy
import json

import pytest
import torch
import tyro
from p7_policy_fixtures import fixture, start_batch

from supermimic.hoi.anchor_initialization import expand_policy_weights
from supermimic.hoi.policy import HOIActor, HOICritic
from supermimic.hoi.policy_features import feature_schema, policy_goal
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.imagination.policy_trainer import frozen_parameters
from supermimic.kinematics.rotations import quat_from_rotvec, quat_mul


def test_one_anchor_switch_and_versioned_features():
    cfg = tyro.cli(HOITrainConfig, args=["--env.anchor-obs"])
    cfg.validate()
    assert cfg.env.anchor_obs and cfg.policy_trainer.anchor_obs
    assert HOITrainConfig().env.anchor_obs
    legacy = tyro.cli(HOITrainConfig, args=["--env.no-anchor-obs"])
    legacy.validate()
    assert not legacy.env.anchor_obs and not legacy.policy_trainer.anchor_obs
    old, new = feature_schema(), feature_schema(True)
    assert old["dimensions"]["goal"] == 830 and old["dimensions"]["critic"] == 1015
    assert new["dimensions"]["goal"] == 839 and new["dimensions"]["critic"] == 1024
    assert old["schema"] != new["schema"]
    json.dumps(new, allow_nan=False)


def test_anchor_breaks_joint_translation_alias_and_exposes_yaw():
    fx = fixture(anchor=True)
    st = start_batch(fx, (350,))
    translated = st.state.clone()
    translated[:, :2] += 0.7
    translated[:, 71:73] += 0.7
    # This shared drift is invisible in the original local observation and goal.
    observe = fx.trainer.observation_adapter.observation
    torch.testing.assert_close(observe(st.state, st.prev_action, st.xi),
                               observe(translated, st.prev_action, st.xi), atol=1e-12, rtol=1e-12)
    make = lambda state, enabled: policy_goal(fx.registry, st.clip_id, st.local_frame, state,
                                             fx.wm, anchor_obs=enabled)
    torch.testing.assert_close(make(st.state, False), make(translated, False), atol=0, rtol=0)
    a, b = make(st.state, True), make(translated, True)
    assert (a[:, 680:683] - b[:, 680:683]).norm() > 0.5
    torch.testing.assert_close(a[:, 683:689], b[:, 683:689], atol=0, rtol=0)
    rotated = st.state.clone()
    rotated[:, 3:7] = quat_mul(quat_from_rotvec(rotated.new_tensor([[0., 0., .6]])), rotated[:, 3:7])
    assert (a[:, 683:689] - make(rotated, True)[:, 683:689]).norm() > .1


def test_physical_goal_matches_every_live_imagined_state_and_gradients():
    fx = fixture(anchor=True, horizon=3)
    st = start_batch(fx, (350, 838))
    with frozen_parameters(fx.wm, fx.critic):
        loss, _, ro, inputs, xi = fx.trainer.actor_loss(st)
        for t in range(len(ro.states)):
            live = t <= ro.lengths
            if not live.any():
                continue
            goal = policy_goal(fx.registry, st.clip_id[live], ro.context.local_frames[t, live],
                               ro.states[t, live], fx.wm, anchor_obs=True)
            torch.testing.assert_close(goal, inputs[1][t, live], atol=1e-12, rtol=1e-12)
        loss.backward()
    grad = fx.policy.decoder.net[0].weight.grad[:, 1058:1067]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    assert all(p.grad is None for p in fx.wm.parameters())
    X, Y, _, _ = fx.trainer.critic_batch(ro, xi, inputs)
    fx.critic.zero_grad(set_to_none=True)
    (fx.critic(*X) - Y).square().mean().backward()
    grad = fx.critic.mlp.net[0].weight.grad[:, 828:837]
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_transfer_preserves_actor_critic_functions_and_can_learn_anchor():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    old_a, old_c = HOIActor().double(), HOICritic().double()
    new_a, new_c = HOIActor(True).double(), HOICritic(True).double()
    a, c = expand_policy_weights(new_a, new_c, old_a.state_dict(), old_c.state_dict())
    new_a.load_state_dict(a)
    new_c.load_state_dict(c)
    obs, goal, anchor = torch.randn(3, 1080, dtype=torch.float64), torch.randn(3, 830, dtype=torch.float64), torch.randn(3, 9, dtype=torch.float64)
    expanded = torch.cat((goal[:, :680], anchor, goal[:, 680:]), -1)
    features, xi, root = [torch.randn(3, n, dtype=torch.float64) for n in (148, 33, 4)]
    torch.testing.assert_close(new_a(obs, expanded), old_a(obs, goal), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(new_c(features, expanded, xi, root), old_c(features, goal, xi, root), atol=1e-12, rtol=1e-12)
    new_a(obs, expanded).square().sum().backward()
    assert new_a.decoder.net[0].weight.grad[:, 1058:].norm() > 0
    bad = copy.deepcopy(old_a.state_dict())
    bad["robot_encoder.scale"][0] += 1
    with pytest.raises(ValueError, match="fixed policy buffer"):
        expand_policy_weights(new_a, new_c, bad, old_c.state_dict())
    # Raw full-resume loading must still reject an old tensor layout.
    with pytest.raises(RuntimeError, match="size mismatch"):
        new_a.load_state_dict(old_a.state_dict(), strict=True)
