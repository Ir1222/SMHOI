#!/usr/bin/env bash
# Explicitly approved bounded experiment; does not promote full-training defaults.
# Execute through validation_command.py with the recorded remaining budget.
set -euo pipefail
run_name=${1:?Usage: bash configs/hoi/critic_lr_validation.sh RUN_NAME [--resume EXACT_CHECKPOINT]}
shift
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo_dir"
exec env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train \
  --run-name "$run_name" --log-root logs/hoi_validation_20261114 \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz \
  --policy-trainer.critic-lr 0.00002 \
  --schedule.max-hours 0.22 --schedule.checkpoint-interval 350 "$@"
