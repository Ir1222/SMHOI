"""Local response diagnostics preserve units, zero directions and raw failures."""
import importlib.util
from pathlib import Path

import torch

spec=importlib.util.spec_from_file_location('native_response',Path(__file__).parents[2]/'scripts/hoi/probe_native_action_response.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_state_reward_removes_only_the_known_direct_action_path():
    action=torch.tensor([[1.,2.]],dtype=torch.float64,requires_grad=True)
    state=torch.tensor([[3.,4.]],dtype=torch.float64,requires_grad=True)
    direct=-action.square().sum(-1);state_score=-state.square().sum(-1)
    score=module.state_reward({'total':state_score+direct,'action_rate_l2':direct})
    score.sum().backward()
    torch.testing.assert_close(score,state_score)
    assert not action.grad.any()
    torch.testing.assert_close(state.grad,-2*state)


def test_normalized_gradient_and_zero_world_keep_inputs_and_rng():
    template=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float64);original=template.clone()
    coefficients=torch.tensor([[3.,4.],[0.,0.]],dtype=torch.float64)
    rng=torch.get_rng_state().clone()
    direction,norm,score=module.normalized_ascent(lambda delta:(delta*coefficients).sum(-1),template)
    torch.testing.assert_close(direction,torch.tensor([[.6,.8],[0.,0.]],dtype=torch.float64))
    torch.testing.assert_close(norm,torch.tensor([5.,0.],dtype=torch.float64))
    assert not score.any() and torch.equal(template,original) and torch.equal(rng,torch.get_rng_state())


def test_response_summary_keeps_raw_wrong_signs_and_separates_repeat_noise():
    predicted=torch.tensor([.01,.02,.03]);native=torch.tensor([.01,-.02,.000001]);repeat=torch.tensor([0.,0.,.001])
    result=module.response_stats(predicted,native,repeat,torch.tensor([True,True,True]))
    assert result['worlds']==3 and result['resolved_worlds']==2
    assert result['resolved_sign_agreement']==.5
    assert result['native_plus_minus']['min']<0
    empty=module.response_stats(predicted,native,repeat,torch.zeros(3,dtype=torch.bool))
    assert empty['worlds']==0 and empty['resolved_sign_agreement'] is None


def test_production_reward_and_coupled_wm_gradient_match_small_finite_response():
    from types import SimpleNamespace
    from p7_policy_fixtures import fixture,start_batch
    from supermimic.imagination.policy_trainer import frozen_parameters
    fx=fixture(anchor=True,horizon=2);start=start_batch(fx,(350,500))
    owner=SimpleNamespace(device='cpu',wm=fx.wm,recorder=SimpleNamespace(registry=fx.registry,reward=fx.reward))
    initial={'state':start.state,'xi':start.xi,'previous_action':start.prev_action,'clip':start.clip_id,'frame':start.local_frame}
    clean=torch.zeros(2,29,dtype=torch.float64);executed=clean+.01
    with frozen_parameters(fx.wm):
        direction,norm,_=module.normalized_ascent(lambda delta:module.predicted(owner,initial,clean,executed,delta)[1],clean)
    eps=1e-5
    with torch.no_grad():
        plus=module.predicted(owner,initial,clean,executed,eps*direction)[1]
        minus=module.predicted(owner,initial,clean,executed,-eps*direction)[1]
    torch.testing.assert_close((plus-minus)/(2*eps),norm,rtol=2e-4,atol=1e-7)
    assert norm.min()>0 and all(p.grad is None for p in fx.wm.parameters())
