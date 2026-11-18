import importlib.util
from pathlib import Path
import sys

import torch

scripts=Path(__file__).parents[2]/'scripts/hoi';sys.path.insert(0,str(scripts))
spec=importlib.util.spec_from_file_location('same_start',scripts/'probe_actor_same_start.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_recorded_initial_history_switches_to_new_state_after_ten_observations():
    class Adapter:
        def observation(self,s,a,x):return s+100
    h=torch.arange(10.).reshape(10,1,1);adapter=m.ObservedInitialHistory(Adapter(),h)
    for i in range(10):torch.testing.assert_close(adapter.observation(torch.zeros(1,1),None,None),h[i])
    torch.testing.assert_close(adapter.observation(torch.ones(1,1),None,None),torch.tensor([[101.]]))


def test_initial_input_preserves_recorded_goal_only_for_first_action():
    p=m.InitialPolicyInput(lambda x,g:x+g,torch.tensor([2.]),torch.tensor([3.]))
    torch.testing.assert_close(p(torch.tensor([2.]),torch.tensor([9.])),torch.tensor([5.]))
    torch.testing.assert_close(p(torch.tensor([4.]),torch.tensor([9.])),torch.tensor([13.]))


def test_observed_return_does_not_include_respawn():
    b={'records':[{'valid':torch.tensor([True]),'reward':torch.tensor([2.])},
                  {'valid':torch.tensor([False]),'reward':torch.tensor([100.])}]}
    torch.testing.assert_close(m.observed_return(b,.9),torch.tensor([2.]))
