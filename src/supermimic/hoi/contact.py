"""Native contact capacity checks and control-interval state capture."""

import torch

HAND_BODIES = {
    side: (f"{side}_wrist_pitch_link", f"{side}_wrist_yaw_link") for side in ("left", "right")
}


def assert_contact_capacity(env) -> None:
    """Fail closed on any Warp overflow, saturated buffers or invalid force.

    Calibration calls this after EVERY physics solve, before a later forward
    resets overflow bits. This host synchronization is intentional in P1.
    """
    overflow = env.sim.data.overflow[:]
    if torch.any(overflow != 0):
        raise RuntimeError(f"MuJoCo Warp overflow flags: {overflow.cpu().tolist()}")
    if torch.any(env.sim.data.nefc[:] > env.cfg.sim.njmax):
        raise RuntimeError("MuJoCo constraint capacity exceeded")
    if int(env.sim.data.nacon[0]) > env.sim.wp_data.naconmax:
        raise RuntimeError("MuJoCo shared contact capacity exceeded")


def capacity_metric(env):
    assert_contact_capacity(env)
    return torch.zeros(env.num_envs, device=env.device)


class IntervalCapture:
    """Retain the reached state before native auto-reset can overwrite it."""

    def __init__(self, env, state_io):
        if env.cfg.decimation != 4 or abs(env.physics_dt - 0.005) > 1e-12:
            raise ValueError("Expected four .005-second substeps")
        self.env, self.io = env, state_io
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.next_state = torch.zeros(env.num_envs, 84, device=env.device)

    def sample(self):
        if torch.any(self.count >= 4):
            raise RuntimeError("Unconsumed control interval")
        self.next_state.copy_(self.io.read())
        self.count += 1

    def consume(self, ids):
        if torch.any(self.count[ids] != 4):
            raise RuntimeError("Incomplete control interval")
        self.count[ids] = 0

    def reset(self, ids):
        self.count[ids] = 0
