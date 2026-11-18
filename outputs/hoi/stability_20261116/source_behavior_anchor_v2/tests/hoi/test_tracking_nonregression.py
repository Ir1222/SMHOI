import importlib.util
from pathlib import Path

p=Path(__file__).resolve().parents[2]/'scripts/hoi/assess_tracking_nonregression.py'
spec=importlib.util.spec_from_file_location('quality_assessment',p)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_low_mean_error_cannot_hide_incomplete_task_or_other_tracking_regression():
    protocol={'limits':{'joint_rmse_rad':{'mean':.2,'p95':.3}}}
    episode={'start_frame':0,'steps':400,'end_reason':'robot_failure',
        'tracking':{'tracking_gate_pass':False,'all':{'joint_rmse_rad':{'mean':.01,'p95':.02}}}}
    assert not module.assess(episode,protocol)['pass']
    episode.update(steps=839,end_reason='clip_end')
    episode['tracking']['tracking_gate_pass']=True
    episode['tracking']['all']['joint_rmse_rad']['p95']=.31
    report=module.assess(episode,protocol)
    assert not report['combined_tracking_pass']
    assert report['violations'][0]['statistic']=='p95'
    episode['tracking']['all']['joint_rmse_rad']['p95']=.3
    assert module.assess(episode,protocol)['combined_tracking_pass']
