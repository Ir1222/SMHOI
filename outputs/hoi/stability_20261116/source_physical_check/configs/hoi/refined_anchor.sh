#!/usr/bin/env bash
# Stage 1: original reference/reward + current-frame anchor position/rotation.
# Scratch: bash configs/hoi/refined_anchor.sh RUN_NAME
# Transfer: ... RUN_NAME --initialize-from logs/hoi_refined_full_v3_continue/hoi_0018350.pt
# Resume a NEW anchor run: ... RUN_NAME --resume logs/PREVIOUS_ANCHOR_RUN/hoi_XXXXXXX.pt
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec bash "$repo_dir/configs/hoi/refined_full.sh" "$@" --env.anchor-obs
