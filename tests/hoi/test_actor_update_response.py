"""The diagnostic must preserve fixed buffers and retain terminal failures."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

scripts=Path(__file__).parents[2]/'scripts/hoi'
sys.path.insert(0,str(scripts))
spec=importlib.util.spec_from_file_location('actor_update_response',scripts/'probe_actor_update_response.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_interpolation_exact_endpoints_and_fixed_buffers():
    old={'w':torch.tensor([1.,2.]),'fixed':torch.tensor([4],dtype=torch.int64)}
    new={'w':torch.tensor([3.,6.]),'fixed':old['fixed'].clone()}
    for scale,expected in [(0.,[1.,2.]),(.25,[1.5,3.]),(1.,[3.,6.])]:
        result=m.interpolate_policy(old,new,{'w'},scale)
        torch.testing.assert_close(result['w'],torch.tensor(expected))
        assert torch.equal(result['fixed'],old['fixed'])
    new['fixed']+=1
    with pytest.raises(ValueError,match='fixed_buffer'):m.interpolate_policy(old,new,{'w'},.25)


def test_adam_source_clone_is_unchanged_and_scaled_step_is_not_scaled_gradient():
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.Adam([parameter],lr=.1,betas=(.9,.95))
    parameter.grad=torch.tensor([2.]);opt.step()
    source=m.ck.cpu_tree(opt.state_dict());before=m.ck.cpu_tree(source)
    opt.load_state_dict(m.ck.cpu_tree(source));initial=parameter.detach().clone()
    parameter.grad=torch.tensor([-1.]);opt.step()
    m.assert_tree_equal(source,before)
    proposal=parameter.detach().clone()
    half=m.interpolate_policy({'w':initial},{'w':proposal},{'w'},.25)['w']
    torch.testing.assert_close(half-initial,.25*(proposal-initial))
    opt.load_state_dict(m.ck.cpu_tree(source));m.assert_tree_equal(opt.state_dict(),source)


def test_tree_check_catches_counter_and_moment_changes():
    state={'step':torch.tensor(3.),'moments':[torch.tensor([2.])],'counter':4}
    m.assert_tree_equal(state,m.ck.cpu_tree(state))
    bad=m.ck.cpu_tree(state);bad['moments'][0]+=1
    with pytest.raises(ValueError):m.assert_tree_equal(state,bad)


@pytest.mark.parametrize("per_hand",[False,True])
def test_terminal_return_keeps_failure_and_masks_respawn_reward(per_hand):
    def branch(fail=False):
        rows=[]
        for t in range(16):
            valid=torch.tensor([not fail or t==0,True])
            rows.append({'valid':valid,'physical_failure':torch.tensor([fail and t==0,False]),
                'reward':torch.tensor([1. if t==0 else 100.,1.]),'bilateral':torch.tensor([True,True]),
                'desired_contact':torch.ones((2,2) if per_hand else (2,),dtype=torch.bool),'root_xy_m':torch.zeros(2),'box_position_m':torch.zeros(2),
                'action':torch.zeros(2,3)})
        return {'initial':{'frame':torch.tensor([300,300])},'records':rows}
    base=branch();failed=branch(True)
    result=m.summarize_branch(failed,base,1.)['carry']['horizons']['4']
    assert result['physical_failures_all_starts']==1
    assert result['common_reached_worlds']==1
    assert result['discounted_return_change_all_starts']['mean']==-150.
    assert result['bilateral_expected_frames']==5
