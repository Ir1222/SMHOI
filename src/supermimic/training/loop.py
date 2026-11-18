"""SuperMimic training loop (paper Algorithm A.1): collect -> fit world model -> improve policy."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from supermimic.config import TrainConfig
from supermimic.training.distributed import (
    allreduce_mean,
    finalize,
    init_distributed,
)
from supermimic.training.schedule import cosine_lr


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.configure_task()
        self.rank, local_rank, self.world = init_distributed()
        self.is_main = self.rank == 0
        if self.world > 1:
            cfg.device = f"cuda:{local_rank}"
            # Paper: lr x sqrt(2) for 2 GPUs (each GPU keeps its own 4096 envs and buffer).
            cfg.wm_trainer.lr *= self.world**0.5
            cfg.policy_trainer.lr *= self.world**0.5
            cfg.policy_trainer.critic_lr *= self.world**0.5
        torch.manual_seed(cfg.seed + 1000 * self.rank)
        self.device = cfg.device
        self.log_dir = Path(cfg.log_root) / cfg.run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.is_main:
            (self.log_dir / "config.json").write_text(
                json.dumps(asdict(cfg), indent=2, default=str)
            )
        self.writer = SummaryWriter(str(self.log_dir / "tb")) if self.is_main else None

        self.max_step_reward = self.construct_components()
        env = self.env

        # Episode statistics of the training env (paper's "training return").
        self.ep_reward_sum = torch.zeros(env.num_envs, device=self.device)
        self.ep_len = torch.zeros(env.num_envs, device=self.device)
        self.iteration = 0
        self.start_iteration = 0  # warm-up (buffer refill) counts from here, also after a resume
        self.num_updates = 0
        self._utd_acc = 0.0
        if cfg.resume is not None:
            self.load(cfg.resume)

    def configure_task(self):
        raise NotImplementedError

    def construct_components(self):
        raise NotImplementedError

    # ------------------------------------------------------------------ checkpoints

    def save(self, name="ckpt_latest.pt"):
        raise NotImplementedError

    def load(self, path):
        raise NotImplementedError

    # ------------------------------------------------------------------ main loop

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        return self.policy(obs["policy"], obs["goal"])

    def updates_ready(self) -> bool:
        """Task hook; the original Robot replay-fill schedule is the default."""
        return self.iteration - self.start_iteration >= self.cfg.schedule.warmup_iterations

    def policy_updates_enabled(self) -> bool:
        return True

    def update_completed(self, wm_metrics, policy_metrics) -> None:
        """Optional task progress hook, after the original optimizers have run."""

    def log_task_metrics(self) -> None:
        """Optional task diagnostics at the existing logging boundary."""

    def online_error_ready(self) -> bool:
        return self.buffer.size > 2048

    def stop_requested(self) -> bool:
        """Optional task hook; evaluated only after a complete control/update interval."""
        return False

    def run(self) -> None:
        cfg = self.cfg
        sch = cfg.schedule
        env = self.env
        obs, _ = env.reset()
        t_start = time.time()
        timers = {"sim": 0.0, "wm": 0.0, "policy": 0.0}
        agg: dict[str, float] = {}
        agg_n = 0
        finished_returns: list[float] = []
        finished_lens: list[float] = []
        last_log = time.time()

        while self.iteration < sch.total_iterations:
            # ---------------- (1) collect one vectorised env step
            t0 = time.perf_counter()
            action = self.act(obs)
            obs, rew, term, tout, _extras = env.step(action)
            self.ep_reward_sum += rew
            self.ep_len += 1
            done = term | tout
            if done.any():
                ids = done.nonzero().squeeze(-1)
                lens = self.ep_len[ids]
                norm_ret = self.ep_reward_sum[ids] / (self.max_step_reward * lens.clamp_min(1))
                finished_returns.extend(norm_ret.tolist())
                finished_lens.extend(lens.tolist())
                self.ep_reward_sum[ids] = 0.0
                self.ep_len[ids] = 0.0
            torch.cuda.synchronize()
            timers["sim"] += time.perf_counter() - t0
            self.iteration += 1

            # ---------------- (2)+(3) updates at the configured update-to-data ratio
            if self.updates_ready():
                self._utd_acc += sch.updates_per_env_step
                while self._utd_acc >= 1.0:
                    self._utd_acc -= 1.0
                    lr = cosine_lr(
                        self.iteration,
                        sch.total_iterations,
                        cfg.wm_trainer.lr,
                        sch.lr_final_ratio,
                        sch.lr_decay_fraction,
                    )
                    self.wm_trainer.set_lr(lr)
                    self.policy_trainer.set_lr(lr * cfg.policy_trainer.lr / cfg.wm_trainer.lr)
                    t0 = time.perf_counter()
                    m_wm = self.wm_trainer.update(self.buffer)
                    torch.cuda.synchronize()
                    timers["wm"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    m_pi = {}
                    if self.policy_updates_enabled():
                        for _ in range(sch.policy_updates_per_wm_update):
                            m_pi = self.policy_trainer.update(self.buffer)
                    torch.cuda.synchronize()
                    timers["policy"] += time.perf_counter() - t0
                    self.num_updates += 1
                    self.update_completed(m_wm, m_pi)
                    for k, v in m_wm.items():
                        agg[f"wm/{k}"] = agg.get(f"wm/{k}", 0.0) + v
                    for k, v in m_pi.items():
                        agg[f"policy/{k}"] = agg.get(f"policy/{k}", 0.0) + v
                    agg["lr"] = lr
                    agg_n += 1

            # ---------------- logging / checkpoints
            if self.iteration % sch.log_interval == 0:
                it = self.iteration
                elapsed = time.time() - t_start
                if self.world > 1:
                    # Every rank must issue the same collectives: reduce (sum, count) unconditionally.
                    tot = allreduce_mean(float(sum(finished_returns))) * self.world
                    cnt = allreduce_mean(float(len(finished_returns))) * self.world
                    finished_returns = [tot / cnt] if cnt > 0 else []
                    n_finished = round(cnt)
                else:
                    n_finished = len(finished_returns)
                if not self.is_main:
                    agg, agg_n = {}, 0
                    finished_returns, finished_lens = [], []
                    timers = {k: 0.0 for k in timers}
                elif agg_n > 0:
                    for k, v in agg.items():
                        self.writer.add_scalar(k, v / (agg_n if k != "lr" else 1), it)
                if not self.is_main:
                    tr = float("nan")
                elif finished_returns:
                    tr = sum(finished_returns) / len(finished_returns)
                    self.writer.add_scalar("train/episode_norm_return", tr, it)
                    self.writer.add_scalar(
                        "train/episode_len", sum(finished_lens) / max(len(finished_lens), 1), it
                    )
                else:
                    tr = float("nan")
                with torch.no_grad():
                    if self.is_main and self.online_error_ready():
                        err = self.wm_trainer.online_error(self.buffer, n=1024, k=8)
                        self.writer.add_scalar("wm/online_nse_1step", float(err[0]), it)
                        self.writer.add_scalar("wm/online_nse_8step", float(err[-1]), it)
                    else:
                        err = None
                if self.is_main:
                    self.log_task_metrics()
                    for k, v in timers.items():
                        self.writer.add_scalar(f"time/{k}_s_per_iter", v / sch.log_interval, it)
                    self.writer.add_scalar("time/hours", elapsed / 3600, it)
                    self.writer.add_scalar("time/updates", self.num_updates, it)
                    self.writer.add_scalar(
                        "sampler/entropy", float(self.command.metrics["sampling_entropy"][0]), it
                    )
                    self.writer.add_scalar(
                        "sampler/bin_return_mean", float(self.command.bin_return.mean()), it
                    )
                    dt_log = time.time() - last_log
                    last_log = time.time()
                    # HOI reports weighted physical components, Robot reports NSE.
                    one_key = (
                        "wm/nse_1step"
                        if "wm/nse_1step" in agg
                        else "wm/weighted_component_mean_1step"
                    )
                    one_label = "nse1" if one_key == "wm/nse_1step" else "weighted_mse1"

                    def measured(value, digits=3):
                        return "n/a" if value is None else f"{value:.{digits}f}"

                    one = agg[one_key] / agg_n if one_key in agg else None
                    imagined = (
                        agg["policy/imag_return_undisc"] / agg_n
                        if "policy/imag_return_undisc" in agg
                        else None
                    )
                    survival = (
                        agg["policy/imag_survival_H"] / agg_n
                        if "policy/imag_survival_H" in agg
                        else None
                    )
                    msg = (
                        f"it {it} | {elapsed / 3600:.2f} h | {sch.log_interval / dt_log:.1f} it/s | updates {self.num_updates} | "
                        f"train_ret {measured(tr if n_finished else None)} (n={n_finished}) | "
                        f"wm {one_label} {measured(one, 4)} nse8 {measured(float(err[-1]) if err is not None else None, 4)} | "
                        f"imag_ret {measured(imagined)} surv {measured(survival)} | "
                        f"t sim/wm/pi {timers['sim']:.1f}/{timers['wm']:.1f}/{timers['policy']:.1f}s"
                    )
                    print(msg, flush=True)
                agg, agg_n = {}, 0
                finished_returns, finished_lens = [], []
                timers = {k: 0.0 for k in timers}
            if self.iteration % sch.checkpoint_interval == 0:
                self.save("ckpt_latest.pt")
                self.save(f"ckpt_{self.iteration:07d}.pt")
            if self.stop_requested():
                if self.is_main:
                    print("[INFO] stop requested at complete update boundary; saving", flush=True)
                break
            if sch.max_hours is not None and self.iteration % sch.log_interval == 0:
                stop = float((time.time() - t_start) / 3600 > sch.max_hours)
                if self.world > 1:
                    stop = allreduce_mean(
                        stop
                    )  # rank 0's clock decides (all ranks agree on the mean > 0)
                if stop > 0:
                    if self.is_main:
                        print("[INFO] max_hours reached, stopping")
                    break
        self.save("ckpt_latest.pt")
        if self.writer is not None:
            self.writer.flush()
        finalize()
