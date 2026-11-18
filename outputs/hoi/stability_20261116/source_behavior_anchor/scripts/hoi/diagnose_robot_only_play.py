"""Read-only physical evaluation of the other repository's trained Robot policy."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.metrics_manager import MetricsTermCfg

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg
from supermimic.eval.benchmark import load_policy_from_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    policy, source_config = load_policy_from_checkpoint(a.checkpoint, "cuda:0")
    cfg = make_env_cfg(
        SuperMimicEnvCfgArgs(
            npz_files=[str(a.motion)],
            num_envs=1,
            action_noise_std=0,
            obs_noise=False,
            reset_noise=False,
            domain_randomization=False,
            sampling_mode="start",
            record_transitions=False,
            episode_length_s=100,
            seed=0,
        )
    )
    rows = []
    control_step = 0
    cpu_data = None

    def probe(env):
        nonlocal cpu_data
        m = env.sim.mj_model
        if cpu_data is None:
            cpu_data = mujoco.MjData(m)
        cpu_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(m, cpu_data)
        contact = [
            -float(c.dist)
            for c in cpu_data.contact
            if c.dist < 0 and any("foot" in m.geom(int(g)).name for g in (c.geom1, c.geom2))
        ]
        rows.append(
            {
                "control_step": control_step,
                "substep": len(rows),
                "max_foot_penetration_m": max(contact, default=0),
                "overflow": env.sim.data.overflow[:].cpu().tolist(),
            }
        )
        return torch.zeros(1, device=env.device)

    cfg.metrics["reset_geometry_probe"] = MetricsTermCfg(func=probe, per_substep=True)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        cmd = env.command_manager.get_term("motion")
        cmd.forced_frame[:] = 0
        obs, _ = env.reset()
        probe(env)
        ret = 0.0
        end = "step_limit"
        with torch.no_grad():
            for control_step in range(1, 840):
                obs, r, done, truncated, _ = env.step(policy(obs["policy"], obs["goal"]))
                ret += float(r[0])
                if bool(done[0] or truncated[0]):
                    end = "robot_failure" if bool(done[0]) else "clip_end_or_timeout"
                    break
        values = [r["max_foot_penetration_m"] for r in rows]
        result = {
            "checkpoint": str(a.checkpoint),
            "source_config": source_config,
            "steps": control_step,
            "end_reason": end,
            "reward_sum": ret,
            "optimizer_updates": 0,
            "initial_penetration_m": values[0],
            "all_substep_max_m": max(values),
            "after_first_10_controls_max_m": max(
                (r["max_foot_penetration_m"] for r in rows if r["control_step"] > 10), default=0
            ),
            "p50_p95_p99_m": np.percentile(values, [50, 95, 99]).tolist(),
            "substeps_above_1mm": sum(x > 0.001 for x in values),
            "records": rows,
            "scope": "Actual old-repository trained Robot-only Actor, frame0; original solver and native reset, no parameter updates or data collection for training.",
        }
        (a.output / "robot_play.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(
            json.dumps({k: v for k, v in result.items() if k not in ("records", "source_config")})
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
