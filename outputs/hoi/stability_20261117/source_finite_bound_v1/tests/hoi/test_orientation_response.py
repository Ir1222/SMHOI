"""World-axis finite rotation and quaternion sign must not be confused."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

scripts=Path(__file__).resolve().parents[2]/'scripts/hoi';sys.path.insert(0,str(scripts))
spec=importlib.util.spec_from_file_location('orientation_response',scripts/'analyze_orientation_response.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_response_is_world_rotation_and_invariant_to_quaternion_sign():
    from supermimic.kinematics.rotations import quat_mul
    base=torch.tensor([[2**-.5,0,0,2**-.5]],dtype=torch.float64)  # base heading 90 degrees
    angle=torch.tensor(.02,dtype=torch.float64)
    delta=torch.stack((torch.cos(angle/2),angle*0,torch.sin(angle/2),angle*0))[None]
    altered=quat_mul(delta,base)
    _,response=module.rotation_response(base,altered)
    torch.testing.assert_close(response,torch.tensor([[0,.02,0]],dtype=torch.float64),atol=1e-12,rtol=1e-12)
    for a,b in [(base,-altered),(-base,altered),(-base,-altered)]:
        torch.testing.assert_close(module.rotation_response(a,b)[1],response,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(module.rotation_response(base,-base)[1],torch.zeros_like(response),atol=1e-12,rtol=0)
    with pytest.raises(ValueError,match='unit'):module.rotation_response(base*2,altered)
