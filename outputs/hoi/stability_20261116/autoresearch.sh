#!/usr/bin/env bash
# Command ledger, including failed attempts; not an idempotent run-all script.
# Executed commands are appended with result/evidence in autoresearch.jsonl.
set -euo pipefail
cd /home/han/pyx/SMHOI
env PYTHONPATH="$PWD/outputs/hoi/stability_20261116/baseline_source/src" OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  .venv/bin/python outputs/hoi/stability_20261116/baseline_source/scripts/hoi/evaluate_suite.py \
  --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt \
  --output outputs/hoi/stability_20261116/baseline_eval_5000_seed1 \
  --starts 0 490 --seed 1 --value-calibration

# b0_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0_seed0_u500/hoi_eval_actor_0000250.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# b0_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# b0_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# s1_train_screen
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/train_stability_candidate.py --output /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1_seed0_u500 --variant s1 --actor-updates 500

# s1_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1_seed0_u500/hoi_eval_actor_0000250.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s1_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s1_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# s2_train_screen
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/train_stability_candidate.py --output /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2_seed0_u500 --variant s2 --actor-updates 500

# s2_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2_seed0_u500/hoi_eval_actor_0000250.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s2_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s2_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_p1_v2 --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2_seed0_u500/hoi_eval_actor_0000500.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# b0f_train_screen
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/train_stability_candidate.py --output /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0f_seed0_u500 --variant b0 --actor-updates 500 --fork-from /home/han/pyx/SMHOI/logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt

# b0f_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0f_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0f_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# b0f_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0f_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# b0f_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/b0f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/b0f_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# s1f_train_screen
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/train_stability_candidate.py --output /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1f_seed0_u500 --variant s1 --actor-updates 500 --fork-from /home/han/pyx/SMHOI/logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt

# s1f_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1f_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1f_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s1f_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1f_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s1f_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s1f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s1f_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# s2f_train_screen
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/train_stability_candidate.py --output /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500 --variant s2 --actor-updates 500 --fork-from /home/han/pyx/SMHOI/logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt

# Additional nominal evaluation, S2F/250
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2f_u250_eval_seed1 --starts 0 --seed 1 --value-calibration --tracking-metrics

# Additional nominal evaluation, S2F/250
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2f_u250_eval_seed2 --starts 0 --seed 2 --value-calibration --tracking-metrics

# s2f_u250_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2f_u250_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s2f_u500_eval_seed0
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2f_u500_eval_seed0 --starts 0 490 --seed 0 --value-calibration --tracking-metrics

# s2f_u500_eval_seed1
/home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/s2f_u500_eval_seed1 --starts 0 490 --seed 1 --value-calibration --tracking-metrics

# C1 matched origin trials, launched 2026-11-17; sequential GPU training.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u outputs/hoi/stability_20261116/queue_c1_screen.py

# Completed supplementary evaluation; recorded after execution.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002284.pt --output outputs/hoi/stability_20261116/s2f_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

# Completed supplementary evaluation; recorded after execution.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_fork_check --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/s2f_seed0_u500/hoi_eval_actor_0002284.pt --output outputs/hoi/stability_20261116/s2f_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_fork_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_fork_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

# Completed and verified before ledger entry.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/render_saved_rollout.py --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/video_c1_fork_u500_seed0 --label 'C1 full-state fork / +500 Actor updates / seed 0'

# Completed and verified before ledger entry.
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/archive_experiment_checkpoint.py logs/hoi_stability_20261116/s2_seed0_u500/hoi_0001789.pt logs/hoi_stability_20261116/s2f_seed0_u500/hoi_0006249.pt

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/c2_fork_seed0_u500.json

# Completed lossless archive of the unselected initialization branch.
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/archive_experiment_checkpoint.py logs/hoi_stability_20261116/c1_initialize_seed0_u500/hoi_0001789.pt

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c2_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c2_fork_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c2_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c2_fork_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/v3_c1_time_fork_seed0_u500.json

# CPU-only measured-reward reconstruction; no physical/optimizer steps.
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/diagnose_reward_balance.py --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output outputs/hoi/stability_20261116/c1_fork_reward_scale.json
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/diagnose_reward_balance.py --evaluation outputs/hoi/stability_20261116/c2_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output outputs/hoi/stability_20261116/c2_fork_reward_scale.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v3_c1_time_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v3_c1_time_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_time_final_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_time_final_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_critic_time_alias.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v3_c1_time_fork_seed0_u500/hoi_eval_actor_0002284.pt --trajectories /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed0/trajectories.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v3_time_alias

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/supervise_candidate.py --spec /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/planned_specs/v1_c1_time_mc_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_phase_actor_gradients.py --checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/c1_phase_gradients_v2

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_phase_actor_gradients.py --checkpoint logs/hoi_stability_20261116/v3_c1_time_fork_seed0_u500/hoi_eval_actor_0002284.pt --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/v3_phase_gradients_v2

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_phase_actor_gradients.py --checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/c1_phase_gradients_ieee --phases carry --ieee-matmul-check

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/supervise_candidate.py --spec /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/planned_specs/v1_c1_mc_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_time_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_time_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_physical_cache_fit.py --checkpoint logs/hoi_stability_20261116/v1_c1_time_mc_fork_seed0_u500/hoi_0006249.pt --run logs/hoi_stability_20261116/v1_c1_time_mc_fork_seed0_u500 --output outputs/hoi/stability_20261116/time_mc_cache_fit

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_time_check --script /home/han/pyx/SMHOI/scripts/hoi/probe_phase_actor_gradients.py --checkpoint logs/hoi_stability_20261116/time_gpu_resume5/hoi_eval_actor_0000005.pt --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/target_phase_probe_software_check_v2 --phases carry --batch-size 16

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/v2_c1_mc_target_td_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_eval_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_validation_00 --starts 0 --seed 0 --tracking-metrics --value-calibration --scenario-file docs/hoi/perturbation_scenarios_20261116.json --scenario-split validation --scenario-ids validation_00

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_calibration_supplemented.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_eval_seed2/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_validation_00/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_secondary_supplemented.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/analyze_recorded_contact_gaps.py --evaluations outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output outputs/hoi/stability_20261116/no_time_mc_contact_gaps.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_physical_cache_fit.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_0006249.pt --run logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500 --output outputs/hoi/stability_20261116/no_time_mc_cache_fit

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script scripts/hoi/render_saved_rollout.py --evaluation outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/video_no_time_mc_u500_seed0 --label 'C1 + physical MC / +500 Actor / seed 0 / contact gate failed'

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/analyze_value_horizon_scaling.py --evaluations outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v3_c1_time_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_eval_seed2/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_u500_validation_00/evaluation.json outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --output outputs/hoi/stability_20261116/finite_horizon_scaling_diagnostic.json

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/analyze_contact_proximity.py --evaluations outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output outputs/hoi/stability_20261116/no_time_mc_contact_proximity.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_phase_actor_gradients.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --evaluation outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/no_time_mc_phase_gradients

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/plot_physical_value_tradeoff.py --evaluations outputs/hoi/stability_20261116/c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json outputs/hoi/stability_20261116/v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --labels C1 'C1 + MC' 'C1 + time + MC' --output outputs/hoi/stability_20261116/figures/physical_mc_tradeoff

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/v2_c1_mc_target_actor_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/l1_c1_mc_fork_seed0_u500.json > outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500_supervisor.log 2>&1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/audit_wm_failure_coverage.py --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt --output outputs/hoi/stability_20261116/wm_failure_coverage_original5000.json

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/audit_wm_failure_coverage.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/wm_failure_coverage_no_time_mc.json

env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/audit_wm_failure_coverage.py --checkpoint logs/hoi_stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/wm_failure_coverage_target_td.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_wm_replay_failure_fit.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --replay-checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/no_time_mc_replay_failure_fit > outputs/hoi/stability_20261116/no_time_mc_replay_failure_fit.log 2>&1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_wm_replay_failure_fit.py --checkpoint logs/hoi_stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/hoi_eval_actor_0002284.pt --replay-checkpoint logs/hoi_stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/target_td_replay_failure_fit > outputs/hoi/stability_20261116/target_td_replay_failure_fit.log 2>&1

.venv/bin/python scripts/hoi/freeze_source.py outputs/hoi/stability_20261116/source_wm_failure_screen > outputs/hoi/stability_20261116/source_wm_failure_screen_freeze.json

.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json --output outputs/hoi/stability_20261116/l1_mc_u250_secondary.json

.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json --output outputs/hoi/stability_20261116/l1_mc_u250_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/render_saved_rollout.py --evaluation outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json --output outputs/hoi/stability_20261116/video_l1_mc_u250_seed0 --label 'L1 MC +250 | task pass, Box p95 gate pending'

.venv/bin/python scripts/hoi/freeze_source.py outputs/hoi/stability_20261116/source_wm_failure_screen_v2 > outputs/hoi/stability_20261116/source_wm_failure_screen_v2_freeze.json

.venv/bin/python scripts/hoi/plot_wm_failure_coverage.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/l1_c1_mc_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/w1_c1_mc_fork_seed0_u500.json > outputs/hoi/stability_20261116/w1_c1_mc_fork_seed0_u500_supervisor.log 2>&1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_contact_reward_directions.py --evaluation outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/l1_mc_u500_contact_directions_v2

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_contact_reward_directions.py --evaluation outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --output outputs/hoi/stability_20261116/no_time_mc_u500_contact_directions

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_contact_reward_directions.py --evaluation outputs/hoi/stability_20261116/l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json --output outputs/hoi/stability_20261116/l1_mc_u250_contact_directions

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_target_screen --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_mc500_control_tilt_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_target_screen --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_mc500_control_height_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_target_screen --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_mc500_control_completed_contact_fail

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_250_tilt_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_250_height_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002034.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_250_completed_contact_fail

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_c1_mc_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/run_fixed_wm_window_comparison.py --model w1_500

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_500_tilt_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_time_mc_fork_u500_validation_00/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_500_height_failure

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_failure_windows.py --evaluation /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json --model-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/fixed_wm_w1_500_completed_contact_fail

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/audit_wm_failure_coverage.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_0006249.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/wm_failure_coverage_w1_mc.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_wm_failure_screen_v2 --script /home/han/pyx/SMHOI/scripts/hoi/probe_wm_replay_failure_fit.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --replay-checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_0006249.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/w1_mc_replay_failure_fit

# Bounded native teacher intervention; no updates
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/probe_teacher_actions.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_0006249.pt.zst --teacher logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output outputs/hoi/stability_20261116/mc_teacher_action_probe

# Completed bounded teacher-blend evaluations
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-fraction .25 --teacher-joints all --starts 0 --seed 0 --tracking-metrics --output outputs/hoi/stability_20261116/mc_teacher_blend_all_025_seed0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-fraction .25 --teacher-joints all --starts 0 --seed 1 --tracking-metrics --output outputs/hoi/stability_20261116/mc_teacher_blend_all_025_seed1
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-fraction .25 --teacher-joints left_arm --starts 0 --seed 0 --tracking-metrics --output outputs/hoi/stability_20261116/mc_teacher_blend_left_arm_025_seed0
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_target_screen --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --teacher-fraction .25 --teacher-joints left_arm --starts 0 --seed 1 --tracking-metrics --output outputs/hoi/stability_20261116/mc_teacher_blend_left_arm_025_seed1

# Frozen initial gradient calibration, no optimization
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_behavior_anchor --script scripts/hoi/calibrate_behavior_anchor.py --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt --teacher logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output outputs/hoi/stability_20261116/behavior_anchor_calibration_v2

# A1 bounded screen; fixed teacher MSE coefficient .01
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/a1_c1_mc_behavior_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/a1_c1_mc_behavior_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/supervise_candidate.py --spec /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/planned_specs/h1_time_mc_horizon_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_horizon_value --script scripts/hoi/probe_physical_cache_fit.py --checkpoint logs/hoi_stability_20261116/h1_time_mc_horizon_fork_seed0_u500/critic_collection/actor_0001785.pt --run logs/hoi_stability_20261116/h1_time_mc_horizon_fork_seed0_u500 --output outputs/hoi/stability_20261116/h1_initial_cache_fit

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python /home/han/pyx/SMHOI/scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/noise_probe_mc_std01_seed0 --starts 0 --seed 0 --tracking-metrics --diagnostic-action-noise-std 0.1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python /home/han/pyx/SMHOI/scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/noise_probe_mc_std01_seed1 --starts 0 --seed 1 --tracking-metrics --diagnostic-action-noise-std 0.1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python /home/han/pyx/SMHOI/scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/noise_probe_c1_std01_seed0 --starts 0 --seed 0 --tracking-metrics --diagnostic-action-noise-std 0.1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python /home/han/pyx/SMHOI/scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/noise_probe_c1_std01_seed1 --starts 0 --seed 1 --tracking-metrics --diagnostic-action-noise-std 0.1

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/h1_time_mc_horizon_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/supervise_candidate.py --spec /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/planned_specs/m2_time_mc_fresh_fork_seed0_u500.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/analyze_value_calibration.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_calibration.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/assess_tracking_nonregression.py --evaluations /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed0/evaluation.json /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed1/evaluation.json --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/m2_time_mc_fresh_fork_secondary.json

env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python scripts/hoi/summarize_stability_screen.py

# R1 frozen native action response, registered before execution
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_native_action_response.py --checkpoint logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/mc_native_action_response

# R1 C1 comparison registered before execution
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_native_action_response.py --checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/c1_native_action_response

# R2a conditional Actor Adam update, diagnostic only
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_actor_update_response.py --checkpoint logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_0006249.pt.zst --output outputs/hoi/stability_20261116/c1_actor_update_response

# Six bounded R2 parameter-step diagnostics, no training
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/baseline_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_baseline_seed0 --starts 0 --seed 0 --tracking-metrics --value-calibration
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/quarter_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_quarter_seed0 --starts 0 --seed 0 --tracking-metrics --value-calibration
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/full_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_full_seed0 --starts 0 --seed 0 --tracking-metrics --value-calibration
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/baseline_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_baseline_seed1 --starts 0 --seed 1 --tracking-metrics --value-calibration
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/quarter_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_quarter_seed1 --starts 0 --seed 1 --tracking-metrics --value-calibration
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl /home/han/pyx/SMHOI/.venv/bin/python -u scripts/hoi/run_source_snapshot.py --source /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/evaluate_suite.py --checkpoint /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/c1_actor_update_response/full_evaluation.pt --output /home/han/pyx/SMHOI/outputs/hoi/stability_20261116/r2_c1_full_seed1 --starts 0 --seed 1 --tracking-metrics --value-calibration

# R2c same-start decomposition, no native steps or fitting
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_sampled_coverage --script /home/han/pyx/SMHOI/scripts/hoi/probe_actor_same_start.py --directory outputs/hoi/stability_20261116/c1_actor_update_response --output outputs/hoi/stability_20261116/c1_actor_same_start

# S3 frozen complete-policy imagined starts, formal single-factor screen
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/s3_c1_frozen_starts_fork_seed0_u500_spec.json

# Supplement original10000 nominal evaluation; no training/selection data
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/baseline_source --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt --output outputs/hoi/stability_20261116/baseline_eval_10000_seed2 --starts 0 --seed 2 --tracking-metrics --value-calibration

# Second supplement of original10000 nominal repeat
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/baseline_source --script scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt --output outputs/hoi/stability_20261116/baseline_eval_10000_seed0 --starts 0 --seed 0 --tracking-metrics --value-calibration

# CPU support-size geometry audit; original assets unchanged
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python outputs/hoi/stability_20261116/audit_support_size_saved_poses.py

# R0 production-size boundary audit (retains uninterrupted/resumed numerical differences)
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261117/source_r0_replay --script scripts/hoi/check_event_boundary.py --checkpoint logs/hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt --output outputs/hoi/stability_20261117/r0/full4096_final
# R2-E is already running; do not launch a duplicate into this exclusive output.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261117/source_r0_replay --script outputs/hoi/stability_20261117/source_r0_replay/scripts/hoi/train_stability_candidate.py --output logs/hoi_stability_20261117/r2e_original10000_capture --variant b0 --actor-updates 2400 --fork-from logs/hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt --capture-events --checkpoint-interval 1000000
# Persistent watcher, already running: analyze captured event and commit results when finished.
env -u PYTHONPATH .venv/bin/python scripts/hoi/watch_event_capture.py --manifest outputs/hoi/stability_20261117/r2e/manifest.json
# R2-D zero-new-step saved trajectory analysis
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/analyze_saved_task_divergence.py
# R2-D production reward reconstruction, zero new control steps
# Existing output is exclusive; choose a new path in the script for a deliberate rerun.
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py --source outputs/hoi/stability_20261116/source_frozen_starts_v2 --script scripts/hoi/analyze_saved_reward_terms.py

# V4 queue: waits for R2-E, then4096 preflight and2x500 controlled training; manifest pins commands and scripts.
.venv/bin/python -u scripts/hoi/run_finite_bound_screen.py --manifest outputs/hoi/stability_20261117/finite_bound_screen/manifest.json
