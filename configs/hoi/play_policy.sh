#!/usr/bin/env bash
# GUI playback on this Linux workstation: Mesa needs the system C++ runtime.
set -euo pipefail
checkpoint=${1:?Usage: bash configs/hoi/play_policy.sh CHECKPOINT [PLAY_OPTIONS]}
shift
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo_dir"
system_cpp=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
if [[ ! -r "$system_cpp" ]]; then
  echo "System C++ runtime not found: $system_cpp" >&2
  exit 1
fi
export LD_PRELOAD="$system_cpp${LD_PRELOAD:+:$LD_PRELOAD}"
export MUJOCO_GL=glfw
export OMP_NUM_THREADS=1
unset PYTHONPATH
# Fail before loading the checkpoint if the display cannot create a GL context.
.venv/bin/python - <<'PY'
import glfw
if not glfw.init():
    raise SystemExit("GLFW initialization failed; run from the desktop display session.")
try:
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    window = glfw.create_window(160, 120, "HOI graphics check", None, None)
    if not window:
        raise SystemExit(f"GLFW window check failed: {glfw.get_error()}")
    glfw.destroy_window(window)
finally:
    glfw.terminate()
PY
output_dir="logs/hoi_policy_play/$(date +%Y%m%d_%H%M%S)_$$"
exec .venv/bin/python scripts/hoi/play_checkpoint.py \
  --ckpt "$checkpoint" --output-dir "$output_dir" --max-steps 839 --no-headless "$@"
