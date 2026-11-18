#!/usr/bin/env bash
# Default HOI training: anchor position/rotation, fresh WM/Actor/Critic weights.
# Scratch: bash configs/hoi/refined_anchor.sh RUN_NAME
# Transfer: ... RUN_NAME --initialize-from logs/hoi_refined_full_v3_continue/hoi_0018350.pt
# Resume a NEW anchor run: ... RUN_NAME --resume logs/PREVIOUS_ANCHOR_RUN/hoi_XXXXXXX.pt
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec bash "$repo_dir/configs/hoi/refined_full.sh" "$@" --env.anchor-obs
