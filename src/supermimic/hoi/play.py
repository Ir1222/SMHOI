"""Run an Actor in the physical G1-box scene, with no training components."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import time
import torch
import tyro

from supermimic.envs.robot import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES, load_g1_model
from supermimic.envs.sim_context import SimContext
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.hoi.assets import REFERENCE
from supermimic.hoi.asset_manifest import load_runtime_manifest
from supermimic.hoi.policy_checkpoint import load_actor, validate_runtime
from supermimic.hoi.policy_features import HOIObservationAdapter, policy_goal
from supermimic.hoi.reference import ReferenceClip
from supermimic.hoi.reward_reference import ClipBinding, HOIReferenceRegistry
from supermimic.hoi.scene import PhysicalSceneCfg, make_physical_env
from supermimic.hoi.state import JointStateIO, ReferenceResetCache
from supermimic.hoi.state_spec import JointStateSpec
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.world_model.heads import AnalyticHeads


@dataclass
class PlayConfig:
    ckpt: Path
    device: str = "cuda:0"
    headless: bool = False
    max_steps: int = 839
    start_frame: int = 0
    output: Path | None = None


class PolicyRuntime:
    def __init__(self, policy, metadata, device, guard):
        from mjlab.managers.metrics_manager import MetricsTermCfg

        validate_runtime(metadata, guard)

        def configure(cfg):
            cfg.auto_reset = False
            cfg.metrics["hoi_safety"] = MetricsTermCfg(
                func=lambda env: guard.monitor(env), per_substep=True
            )

        self.env = make_physical_env(
            PhysicalSceneCfg(
                num_envs=1, action_noise_std=0, solver_iterations=metadata["identity"]["iterations"]
            ),
            device=device,
            manifest=load_runtime_manifest(),
            configure=configure,
        )
        try:
            guard.attest(self.env, "policy construction")
            self.policy = policy
            self.io = JointStateIO(self.env)
            robot = self.env.scene["robot"]
            q0 = robot.data.default_joint_pos[0].clone()
            heads = AnalyticHeads(
                G1Kinematics(load_g1_model(), device=device),
                TRACKED_BODIES,
                ANCHOR_BODY,
                ROOT_BODY,
                robot.data.soft_joint_pos_limits[0].clone(),
                q0,
            )
            self.geometry = SimpleNamespace(spec=JointStateSpec(device=device), heads=heads)
            reference = ReferenceClip(REFERENCE)
            library = MotionLibrary(
                [reference.path],
                TRACKED_BODIES,
                q0,
                device=device,
                compact=False,
                store_dtype=torch.float32,
            )
            self.registry = HOIReferenceRegistry(
                library,
                [ClipBinding(0, 0, reference)],
                library_sources=[reference.path],
                dt=0.02,
                joint_names=self.io.joint_names,
            )
            self.cache = ReferenceResetCache(reference, self.io.joint_names, device)
            self.adapter = HOIObservationAdapter(self.geometry.spec, q0)
            self.context = SimContext(self.env, r"^(left|right)_foot[1-7]_collision$")
            self.clip = torch.zeros(1, dtype=torch.long, device=device)
            self.frame = self.clip.clone()
        except BaseException:
            self.env.close()
            raise

    @torch.no_grad()
    def reset(self, frame=0):
        self.frame.fill_(frame)
        self.env.reset()
        self.io.write(self.clip, self.cache.frames(self.frame))
        self.state = self.io.read()
        self.xi = self.context.read()
        initial = self.adapter.observation(
            self.state, torch.zeros(1, 29, device=self.env.device), self.xi
        )
        self.history = initial[None].repeat(10, 1, 1)

    @torch.no_grad()
    def action(self):
        goal = policy_goal(
            self.registry,
            self.clip,
            self.frame,
            self.state,
            self.geometry,
            anchor_obs=self.policy.anchor_obs,
        )
        action = self.policy(self.adapter.flatten_history(self.history), goal)
        finite("policy action", action)
        return action

    @torch.no_grad()
    def step(self):
        action = self.action()
        self.env.step(action)
        self.state = self.io.read()
        self.frame += 1
        self.history = torch.cat(
            (self.history[1:], self.adapter.observation(self.state, action, self.xi)[None]), 0
        )
        ref = self.registry.gather(self.clip, self.frame)
        termination = self.geometry.heads.termination_features(
            self.state[:, :3], self.state[:, 3:7], ref.robot
        )
        row = {
            "frame": int(self.frame.item()),
            "action_l2": float(action.norm()),
            "root_position_error_m": float((self.state[:, :3] - ref.robot.root_pos_w).norm()),
            "box_position_error_m": float((self.state[:, 71:74] - ref.box.position).norm()),
            "robot_failure": bool(
                (termination[:, 0].abs() > 0.25) | (termination[:, 1].abs() > 0.8)
            ),
            "clip_end": bool(self.frame.item() == len(self.cache.states) - 1),
        }
        return row

    def close(self):
        self.env.close()


def execute(cfg):
    if not 0 <= cfg.start_frame < 839 or not 1 <= cfg.max_steps <= 839 - cfg.start_frame:
        raise ValueError("Choose start_frame and max_steps within the 840-frame reference")
    if cfg.output is not None and cfg.output.exists():
        raise FileExistsError(cfg.output)
    policy, metadata = load_actor(cfg.ckpt, cfg.device)
    rows, viewer, runtime = [], None, None
    reason = "step_limit"
    with SolverGuard() as guard:
        try:
            runtime = PolicyRuntime(policy, metadata, cfg.device, guard)
            runtime.reset(cfg.start_frame)
            if not cfg.headless:
                import mujoco
                import mujoco.viewer

                model = runtime.env.sim.mj_model
                display = mujoco.MjData(model)
                viewer = mujoco.viewer.launch_passive(model, display)
            for _ in range(cfg.max_steps):
                started = time.monotonic()
                row = runtime.step()
                rows.append(row)
                if viewer is not None:
                    display.qpos[:] = runtime.env.sim.data.qpos[0].cpu().numpy()
                    display.qvel[:] = runtime.env.sim.data.qvel[0].cpu().numpy()
                    mujoco.mj_forward(model, display)
                    viewer.sync()
                    if not viewer.is_running():
                        reason = "viewer_closed"
                        break
                    time.sleep(max(0, 0.02 - (time.monotonic() - started)))
                if row["robot_failure"] or row["clip_end"]:
                    reason = "robot_failure" if row["robot_failure"] else "clip_end"
                    break
        finally:
            if viewer is not None:
                viewer.close()
            if runtime is not None:
                runtime.close()
    result = {
        "checkpoint": str(cfg.ckpt.resolve()),
        "compatibility": metadata["compatibility"],
        "actor_steps": metadata["actor_steps"],
        "anchor_obs": policy.anchor_obs,
        "steps": len(rows),
        "end_reason": reason,
        "optimizer_updates": 0,
        "start_frame": cfg.start_frame,
        "last": rows[-1] if rows else None,
    }
    if cfg.output is not None:
        cfg.output.parent.mkdir(parents=True, exist_ok=True)
        with cfg.output.open("x") as f:
            json.dump({**result, "frames": rows}, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    execute(tyro.cli(PlayConfig))


if __name__ == "__main__":
    main()
