#!/usr/bin/env bash
# Historical commands. Use fresh run names and the remaining authorized budget to rerun.
exit 0
# critic_lr_stop_tests_v10: exit=1; 8.161736 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py tests/hoi/test_training_lr.py tests/hoi/test_preflight_provenance.py tests/hoi/test_training_robot_regression.py tests/hoi/test_training_integration.py::test_shared_run_and_robot_checkpoint_methods_are_identical --basetemp logs/hoi_validation_20261114/critic_lr_test_tmp_v10 --junitxml=logs/hoi_validation_20261114/critic_lr_tests.xml
# critic_lr_cpu_tests_v10: exit=0; 5.116847 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py -k defers_interrupt tests/hoi/test_training_lr.py tests/hoi/test_training_integration.py::test_shared_run_and_robot_checkpoint_methods_are_identical --junitxml=logs/hoi_validation_20261114/critic_lr_cpu_tests.xml
# runtime_provenance_tests_v11: exit=0; 17.323596 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_preflight_provenance.py tests/hoi/test_training_stop.py tests/hoi/test_training_lr.py tests/hoi/test_training_robot_regression.py tests/hoi/test_readme_hoi.py --basetemp logs/hoi_validation_20261114/runtime_test_tmp_v11 --junitxml=logs/hoi_validation_20261114/runtime_tests_v11.xml
# runtime_model_check_v11: exit=0; 7.158917 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --run-name runtime_model_check_v11 --log-root logs/hoi_validation_20261114 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --policy-trainer.critic-lr 0.00002 --schedule.max-hours 0.22 --schedule.checkpoint-interval 350 --check-only
# critic_lr2e5_v11: exit=0; 826.304569 seconds
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_v11
# critic_lr2e5_resume_v11: exit=0; 261.514493 seconds
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_resume_v11 --resume logs/hoi_validation_20261114/critic_lr2e5_v11/hoi_0000500.pt
# resume_state_lr_v11: exit=0; 9.187263 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_resume_state.py --checkpoint logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt --output logs/hoi_validation_20261114/resume_state_lr_v11
# play_lr_v11: exit=0; 9.200038 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play --ckpt logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt --output-dir logs/hoi_validation_20261114/play_lr_v11 --max-steps 839 --headless
# value_feedback_lr_v11: exit=0; 9.188575 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt --output logs/hoi_validation_20261114/value_feedback_lr_v11
# critic_td_lr_v11: exit=0; 9.179825 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_critic_checkpoint.py --checkpoint logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt --output logs/hoi_validation_20261114/critic_td_lr_v11
# play_lr350_v11: exit=0; 9.184300 seconds
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play --ckpt logs/hoi_validation_20261114/critic_lr2e5_v11/hoi_0000350.pt --output-dir logs/hoi_validation_20261114/play_lr350_v11 --max-steps 839 --headless
