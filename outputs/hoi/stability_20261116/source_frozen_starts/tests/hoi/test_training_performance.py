"""Behavioral parity and failure detection for reduced synchronization/FK work."""

import pytest
import torch
from p5_fixtures import fixture, start_batch

from supermimic.hoi.training_safety import finite


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_finite_nested_checks_every_tensor_and_python_scalar(bad):
    for index in range(7):
        values = [torch.ones(3) for _ in range(6)] + [1.0]
        values[index] = torch.tensor([1., bad]) if index < 6 else bad
        with pytest.raises(FloatingPointError):
            finite('nested', {'a': values[:3], 'b': (None, values[3:])})
    finite('finite', {'empty': torch.empty(0), 'integer': torch.arange(3),
                      'nested': [None, 0., torch.ones(4)]})


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_shared_wrist_pose_preserves_geometry_and_state_gradients(dtype):
    fx = fixture(dtype)
    st = start_batch(fx, (300, 430, 549))
    ref = fx.registry.gather(st.clip_id, st.local_frame + 1)
    results = []
    for reuse in (False, True):
        s = st.state.clone().requires_grad_()
        if reuse:
            bodies = fx.heads.robot_bodies(s[:, :71])
            idx = [fx.heads.tracked_idx.tolist().index(i) for i in fx.proximity.wrist_indices.tolist()]
            wrist_pose = (bodies['pos'][..., idx, :], bodies['quat'][..., idx, :])
        else:
            wrist_pose = None
        terms = fx.proximity(s, ref.box.contact, wrist_pose=wrist_pose)
        loss = terms['proximity'].sum() + .01 * terms['eef_pos'].square().sum()
        results.append((terms, torch.autograd.grad(loss, s)[0]))
    tolerance = 2e-5 if dtype == torch.float32 else 1e-10
    for key in results[0][0]:
        torch.testing.assert_close(results[0][0][key], results[1][0][key], atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(results[0][1], results[1][1], atol=tolerance, rtol=tolerance)


def test_imagination_reuses_only_matching_step_diagnostics():
    fx = fixture()
    st = start_batch(fx, (300, 430))
    ref = fx.registry.gather(st.clip_id, st.local_frame + 1)
    step = fx.trainer.step_fn
    action = torch.zeros(2, 29, dtype=st.state.dtype)
    reached = step(st.state, action, action, st.xi, ref)[0]
    cached = step.diagnostics(reached, ref)
    independent = step._diagnostics(reached, ref.box.position, ref.box.quaternion,
                                    ref.box.linear_world, ref.box.angular_world, ref.box.contact)
    for key in independent:
        torch.testing.assert_close(cached[key], independent[key], atol=1e-10, rtol=1e-8)
    changed = reached.clone()
    changed[:, 71] += .03
    assert not torch.equal(step.diagnostics(changed, ref)['box_errors'], cached['box_errors'])
