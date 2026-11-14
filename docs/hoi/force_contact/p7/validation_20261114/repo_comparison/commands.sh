#!/usr/bin/env bash
# Historical commands; review paths and use fresh output names before rerunning.
# This is an evidence transcript, not an instruction to restart the full GPU budget.
exit 0
# compare_original_geometry: 5.112822 s; returncode=0
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /home/han/pyx/SuperMimic-Reproduced/.venv/bin/python scripts/hoi/compare_robot_only_geometry.py --export-robot-only --robot-motion /home/han/pyx/SuperMimic-Reproduced/data/npz/HDMI_RoboOnly/hdmi.npz --output logs/hoi_validation_20261114/compare_original_geometry
# compare_current_geometry: 5.114724 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/compare_robot_only_geometry.py --robot-motion /home/han/pyx/SuperMimic-Reproduced/data/npz/HDMI_RoboOnly/hdmi.npz --original-model logs/hoi_validation_20261114/compare_original_geometry/robot_only.mjb --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --output logs/hoi_validation_20261114/compare_current_geometry
# original_actor_play: 11.212841 s; returncode=1
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SuperMimic-Reproduced/.venv/bin/python scripts/hoi/diagnose_robot_only_play.py --checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --motion /home/han/pyx/SuperMimic-Reproduced/data/npz/HDMI_RoboOnly/hdmi.npz --output logs/hoi_validation_20261114/original_actor_play
# original_actor_play_fixed: 11.206700 s; returncode=0
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SuperMimic-Reproduced/.venv/bin/python scripts/hoi/diagnose_robot_only_play.py --checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --motion /home/han/pyx/SuperMimic-Reproduced/data/npz/HDMI_RoboOnly/hdmi.npz --output logs/hoi_validation_20261114/original_actor_play_fixed
# value_feedback_v4: 9.177919 s; returncode=0
env PYTHONPATH=/home/han/pyx/SMHOI/logs/hoi_validation_20261114/diagnostic_source_v4/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_validation_20261114/resume_final_v4/hoi_0000350.pt --output logs/hoi_validation_20261114/value_feedback_v4
# longer_default_v6: 814.019429 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name longer_default_v6 --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --schedule.max-hours 0.22 --schedule.checkpoint-interval 350
# reset_actor_dynamics: 8.159512 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_reset_dynamics.py --output logs/hoi_validation_20261114/reset_actor_dynamics
# horizon16_v7: 499.647254 s; returncode=-2
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name horizon16_v7 --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --policy-trainer.horizon 16 --schedule.max-hours 0.22 --schedule.checkpoint-interval 350
# wm_start200_v8: 472.063279 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name wm_start200_v8 --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --startup.wm-only-updates 200 --schedule.max-hours 0.10 --schedule.checkpoint-interval 600
# data_ratio512_v9: 223.844532 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name data_ratio512_v9 --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --policy-trainer.batch-size 512 --policy-trainer.horizon 16 --schedule.max-hours 0.055 --schedule.log-interval 25 --schedule.checkpoint-interval 500
# data_ratio512_resume_v9: 212.724667 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name data_ratio512_resume_v9 --resume logs/hoi_validation_20261114/data_ratio512_v9/hoi_0000275.pt --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --policy-trainer.batch-size 512 --policy-trainer.horizon 16 --schedule.max-hours 0.055 --schedule.log-interval 25 --schedule.checkpoint-interval 500
# data_ratio512_resume2_v9: 217.784900 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name data_ratio512_resume2_v9 --resume logs/hoi_validation_20261114/data_ratio512_resume_v9/hoi_0000425.pt --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --policy-trainer.batch-size 512 --policy-trainer.horizon 16 --schedule.max-hours 0.055 --schedule.log-interval 25 --schedule.checkpoint-interval 500
# resume_state512_v9: 10.192700 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_resume_state.py --checkpoint logs/hoi_validation_20261114/data_ratio512_resume2_v9/hoi_0000575.pt --output logs/hoi_validation_20261114/resume_state512_v9
# play512_v9: 9.185523 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play --ckpt logs/hoi_validation_20261114/data_ratio512_resume2_v9/hoi_0000575.pt --output-dir logs/hoi_validation_20261114/play512_v9 --max-steps 839 --headless
# value_feedback512_v9: 9.188120 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_validation_20261114/data_ratio512_resume2_v9/hoi_0000575.pt --output logs/hoi_validation_20261114/value_feedback512_v9
# comparison_regression_tests_v9: 10.201676 s; returncode=0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_readme_hoi.py tests/hoi/test_training_lr.py tests/hoi/test_preflight_provenance.py tests/hoi/test_training_robot_regression.py --basetemp logs/hoi_validation_20261114/comparison_test_tmp_v9 --junitxml=logs/hoi_validation_20261114/comparison_tests.xml
