"""Finite-horizon features, zero-change migration and continuing Adam state."""
import copy

import pytest
import torch
from p7_policy_fixtures import fixture, start_batch

from supermimic.hoi.anchor_initialization import expand_policy_weights
from supermimic.hoi.critic_time import expand_time_weights, expand_time_optimizer, introducing_time
from supermimic.hoi.imagination import HOIPolicyTrainer
from supermimic.hoi.policy import HOIActor, HOICritic
from supermimic.hoi.policy_features import feature_schema, with_remaining_time, critic_features
from supermimic.hoi.training_checkpoint import validate_optimizer
from supermimic.hoi.training_config import HOITrainConfig


def inputs(n=4):
    return tuple(torch.randn(n, width, dtype=torch.float64) for width in (148, 839, 33, 4))


def test_new_input_preserves_old_function_and_rng_then_can_learn_time():
    torch.manual_seed(471)
    old = HOICritic(True).double()
    rng = torch.get_rng_state()
    torch.manual_seed(471)
    new = HOICritic(True, True).double()
    assert torch.equal(rng, torch.get_rng_state())
    x = inputs()
    frames = torch.tensor([0, 789, 838, 839]); lengths = torch.full_like(frames, 840)
    timed = with_remaining_time(x[0], frames, lengths)
    torch.testing.assert_close(timed[:, -1], torch.tensor([1., 50/839, 1/839, 0.], dtype=torch.float64))
    torch.testing.assert_close(old(*x), new(timed, *x[1:]), atol=1e-12, rtol=1e-12)
    new(timed, *x[1:]).sum().backward()
    assert new.mlp.net[0].weight.grad[:, -1].norm() > 0
    assert torch.equal(x[0], timed[:, :148])
    with pytest.raises(ValueError, match='reference time'):
        with_remaining_time(x[0], torch.tensor([0, 1, 2, 840]), lengths)


def test_adam_time_migration_preserves_old_moments_and_step():
    old = HOICritic(True).double(); opt = torch.optim.Adam(old.parameters(), lr=.001)
    old(*inputs()).square().mean().backward(); opt.step()
    new = HOICritic(True, True).double(); newopt = torch.optim.Adam(new.parameters(), lr=.001)
    new.load_state_dict(expand_time_weights(old.state_dict(), new.state_dict()))
    migrated = expand_time_optimizer(opt.state_dict(), newopt, new)
    validate_optimizer(migrated, newopt, 'time-migration')
    newopt.load_state_dict(migrated)
    for oldp, newp in zip(old.parameters(), new.parameters()):
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            a, b = opt.state[oldp][key], newopt.state[newp][key]
            if a.shape != b.shape:
                assert torch.equal(a, b[:, :-1]) and not b[:, -1].any()
            else:
                assert torch.equal(a, b)
    x = inputs(); features = with_remaining_time(x[0], torch.arange(4), torch.full((4,),840))
    newopt.zero_grad(); new(features, *x[1:]).square().mean().backward(); newopt.step()
    assert new.mlp.net[0].weight[:, -1].abs().sum() > 0


def test_imagined_h_plus_one_time_matches_physical_features_and_terminal():
    fx = fixture(anchor=True, horizon=3)
    new = HOICritic(True, True).double()
    new.load_state_dict(expand_time_weights(fx.critic.state_dict(), new.state_dict()))
    fx.critic = new
    fx.trainer = HOIPolicyTrainer(fx.wm, fx.policy, new, fx.registry, fx.reward, fx.trainer.cfg)
    start = start_batch(fx, (789, 838))
    loss, _, ro, built, xi = fx.trainer.actor_loss(start)
    for t in range(len(ro.states)):
        live = t <= ro.lengths
        if not live.any(): continue
        frames = ro.context.local_frames[t, live]; clip = start.clip_id[live]
        ref = fx.registry.gather(clip, frames)
        physical = with_remaining_time(critic_features(ro.states[t, live], ro.previous_actions[t, live],
            ref, fx.wm.spec, fx.wm.support), frames, fx.registry.lengths(clip))
        torch.testing.assert_close(physical, built[0][t, live], atol=1e-12, rtol=1e-12)
    assert built[0][1, 1, -1] == 0  # reached natural terminal, not one extra reward
    assert not built[0][2:, 1].any()  # padding never regresses a value
    loss.backward()
    assert fx.policy.decoder.net[0].weight.grad.norm() > 0
    X, Y, _, _ = fx.trainer.critic_batch(ro, xi, built)
    assert X[0].shape[-1] == 149 and X[0].shape[0] == Y.numel()


def test_legacy_anchor_plus_time_transfer_preserves_both_networks():
    a0, c0 = HOIActor().double(), HOICritic().double()
    a1, c1 = HOIActor(True).double(), HOICritic(True, True).double()
    ast, cst = expand_policy_weights(a1, c1, a0.state_dict(), c0.state_dict())
    a1.load_state_dict(ast); c1.load_state_dict(cst)
    obs, goal = torch.randn(3,1080,dtype=torch.float64), torch.randn(3,830,dtype=torch.float64)
    extended = torch.cat((goal[:, :680], torch.randn(3,9,dtype=torch.float64), goal[:, 680:]), -1)
    features, _, xi, root = inputs(3)
    timed = with_remaining_time(features, torch.tensor([0,789,838]), torch.full((3,),840))
    torch.testing.assert_close(a1(obs, extended), a0(obs, goal), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(c1(timed, extended, xi, root), c0(features, goal, xi, root), rtol=1e-12, atol=1e-12)
    assert feature_schema(True)['dimensions']['critic'] == 1024
    assert feature_schema(True, True)['dimensions']['critic'] == 1025
    assert feature_schema(True, True)['dimensions']['observation'] == 1080
    cfg = HOITrainConfig()
    with pytest.raises(ValueError, match='Dropping'):
        introducing_time({'config': {'stability': {'critic_remaining_time': True}}}, cfg)
