#!/usr/bin/env bash
# Historical test commands; training did not start. Use fresh artifact paths for reruns.
exit 0
# critic_lr_stop_tests_v10: exit=1, charged=8.161736s
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py tests/hoi/test_training_lr.py tests/hoi/test_preflight_provenance.py tests/hoi/test_training_robot_regression.py tests/hoi/test_training_integration.py::test_shared_run_and_robot_checkpoint_methods_are_identical --basetemp logs/hoi_validation_20261114/critic_lr_test_tmp_v10 --junitxml=logs/hoi_validation_20261114/critic_lr_tests.xml
# critic_lr_cpu_tests_v10: exit=0, charged=5.116847s
env -u PYTHONPATH OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py -k defers_interrupt tests/hoi/test_training_lr.py tests/hoi/test_training_integration.py::test_shared_run_and_robot_checkpoint_methods_are_identical --junitxml=logs/hoi_validation_20261114/critic_lr_cpu_tests.xml
