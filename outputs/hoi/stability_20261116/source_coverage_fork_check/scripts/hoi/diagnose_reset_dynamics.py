"""Measure unchanged reference reset relaxation under the scratch Actor, no updates."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco
import torch

from supermimic.hoi.contact import hand_forces_world
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = HOITrainConfig()
    cfg = replace(
        cfg,
        log_root=a.output.parent,
        run_name=a.output.name,
        reset_frames=(0, 155, 406, 453, 460),
        env=replace(
            cfg.env, num_envs=5, sampling_mode="start", action_noise_std=0, replay_capacity=64
        ),
    )
    rows = []
    step = 0
    with SolverGuard() as guard:
        t = HOITrainer(cfg, guard)
        try:
            native_monitor = guard.monitor
            cpu = mujoco.MjData(t.env.raw.sim.mj_model)

            def probe(env, initial=False):
                r = t.recorder
                states = r.io.read().cpu().numpy()
                m = env.sim.mj_model
                forces = hand_forces_world(env.scene).norm(dim=-1).cpu().tolist()
                counts = r.reset_count.cpu().tolist()
                frames = r.frame.cpu().tolist()
                for world, state in enumerate(states):
                    cpu.qpos[r.io.robot_q.cpu().numpy()] = state[:36]
                    cpu.qpos[r.io.box_q.cpu().numpy()] = state[71:78]
                    mujoco.mj_forward(m, cpu)
                    depth = {"foot_ground": 0.0, "hand_box": 0.0, "other": 0.0}
                    for c in cpu.contact:
                        if c.dist >= 0:
                            continue
                        names = [m.geom(int(g)).name for g in (c.geom1, c.geom2)]
                        if "terrain" in names and any("foot" in n for n in names):
                            key = "foot_ground"
                        elif any(n.startswith("box/") for n in names) and any(
                            "hand" in n or "wrist" in n for n in names
                        ):
                            key = "hand_box"
                        else:
                            key = "other"
                        depth[key] = max(depth[key], -float(c.dist))
                    rows.append(
                        {
                            "world": world,
                            "control_step": step,
                            "substep_index": len(rows) // 5,
                            "reset_count": counts[world],
                            "frame_before_control": frames[world],
                            **depth,
                            "hand_force_norm_N": None if initial else forces[world],
                        }
                    )

            def observed(env):
                result = native_monitor(env)
                probe(env)
                return result

            guard.monitor = observed
            obs, _ = t.env.reset()
            starts = t.recorder.frame.cpu().tolist()
            initial_counts = t.recorder.reset_count.cpu().tolist()
            probe(t.env.raw, True)
            done = []
            with torch.no_grad():
                for step in range(1, 31):
                    obs, _, term, timeout, _ = t.env.step(t.act(obs))
                    done.append(
                        {
                            "step": step,
                            "terminated": term.cpu().tolist(),
                            "timeout": timeout.cpu().tolist(),
                        }
                    )
            assert not any(t.learning_safety.steps.values())
            summary = []
            for world, start in enumerate(starts):
                selected = [
                    r
                    for r in rows
                    if r["world"] == world and r["reset_count"] == initial_counts[world]
                ]
                times = {
                    str(k): {
                        name: max(
                            (r[name] for r in selected if r["control_step"] == k), default=None
                        )
                        for name in ("foot_ground", "hand_box", "other")
                    }
                    for k in (0, 1, 2, 5, 10, 20, 30)
                }
                summary.append(
                    {
                        "world": world,
                        "start_frame": start,
                        "by_control_step_max_m": times,
                        "peak_hand_force_N": max(
                            (
                                max(r["hand_force_norm_N"])
                                for r in selected
                                if r["hand_force_norm_N"] is not None
                            ),
                            default=0,
                        ),
                    }
                )
            result = {
                "scope": "Five original reset frames under scratch Actor and unchanged native physics; no PD, optimizer updates, reference projection, or reuse of diagnostic Replay for training. Geometry is measured at post-substep states; sensor forces come from native solve at that substep, not CPU forward.",
                "optimizer_steps": t.learning_safety.steps,
                "starts": starts,
                "summary": summary,
                "terminations": done,
                "records": rows,
                "guard": guard.evidence(),
            }
            (a.output / "reset_dynamics.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps({"starts": starts, "summary": summary}))
        finally:
            t.close()


if __name__ == "__main__":
    main()
