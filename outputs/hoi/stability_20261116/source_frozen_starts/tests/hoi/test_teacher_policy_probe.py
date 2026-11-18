"""Partial action interventions preserve all unselected actuator commands."""
import importlib.util
from pathlib import Path

import pytest
import torch


spec=importlib.util.spec_from_file_location('teacher_policy_probe',Path(__file__).parents[2]/'scripts/hoi/teacher_policy_probe.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_partial_blend_keeps_other_joints_and_input_tensors():
    student=torch.arange(58,dtype=torch.float32).reshape(2,29)
    teacher=-student.clone();old=student.clone();rng=torch.get_rng_state().clone()
    mixed=module.blend_actions(student,teacher,.25,[1,7,18])
    keep=[i for i in range(29) if i not in [1,7,18]]
    assert torch.equal(mixed[:,keep],student[:,keep])
    torch.testing.assert_close(mixed[:,[1,7,18]],student[:,[1,7,18]]*.5)
    assert torch.equal(student,old) and torch.equal(teacher,-old)
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize('fraction,joints',[(0,'all'),(-.1,'all'),(float('nan'),'all'),(.2,'typo')])
def test_bad_blends_fail_before_loading_or_constructing(fraction,joints):
    with pytest.raises(ValueError,match='Invalid evaluation'):
        module.install_teacher_blend(None,Path('missing.pt'),fraction,joints)
