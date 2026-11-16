"""Opt-in complete-start coverage and remaining-horizon normalized difficulty."""

from dataclasses import dataclass
import math

import torch

from supermimic.envs.mdp.commands import MultiClipMotionCommand


@dataclass
class CoverageCfg:
    full_start_ratio: float = 0.0
    phase_uniform_ratio: float = 0.0
    normalized_hard_ratio: float = 0.0
    difficulty_temperature: float = 5.0
    hard_bin_probability_cap: float = 0.20
    min_bin_visits: int = 20

    @property
    def enabled(self):
        return self.full_start_ratio + self.phase_uniform_ratio + self.normalized_hard_ratio > 0

    def validate(self):
        ratios = (self.full_start_ratio, self.phase_uniform_ratio, self.normalized_hard_ratio)
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in ratios) or sum(ratios) > 1 + 1e-8:
            raise ValueError('Coverage probabilities must be nonnegative and sum to at most one')
        if not math.isfinite(self.difficulty_temperature) or self.difficulty_temperature <= 0:
            raise ValueError('Invalid coverage difficulty temperature')
        if not math.isfinite(self.hard_bin_probability_cap) or not 0 < self.hard_bin_probability_cap <= 1:
            raise ValueError('Invalid hard-bin probability cap')
        if self.min_bin_visits < 1:
            raise ValueError('Coverage evidence count must be positive')


def finite_horizon_upper(remaining, gamma, max_reward):
    if (remaining < 1).any():
        raise ValueError('Remaining natural reward horizon must be positive')
    return max_reward * (-torch.expm1(remaining.double() * math.log(gamma))) / (1 - gamma)


@torch.no_grad()
def sampled_phase_metrics(frames, origins):
    """Actual sampled states/transitions, with joint fractions that aggregate safely.

    WM batches have equal size, so their averaged fractions remain valid. A phase
    conditional frame-0 fraction must be computed from joint/phase fractions,
    not by averaging conditional percentages across differently populated batches.
    """
    if frames.shape != origins.shape or not frames.numel():
        raise ValueError('Sample coverage requires aligned, nonempty frames/origins')
    full = origins == 0
    result = {'sampled/from_frame0_fraction': full.float().mean()}
    for name, lo, hi in (('approach',0,260),('carry',260,490),('place',490,550),('release',550,620),('return',620,840)):
        phase = (frames >= lo) & (frames < hi)
        result['sampled/'+name+'/fraction'] = phase.float().mean()
        result['sampled/'+name+'/from_frame0_joint_fraction'] = (phase & full).float().mean()
    return result


def bounded_hard_probabilities(score, counts, cfg):
    n = len(score)
    if cfg.hard_bin_probability_cap < 1 / n:
        raise ValueError('Hard-bin cap cannot be smaller than uniform probability')
    # Unvisited bins have neutral optimistic quality. Only sampling uses clipping.
    quality = torch.where(counts >= cfg.min_bin_visits, score, torch.ones_like(score))
    p = torch.softmax(-cfg.difficulty_temperature * quality.clamp(-1, 1), 0)
    uniform = 1 / n
    coefficient = ((cfg.hard_bin_probability_cap - uniform) / (p.max() - uniform).clamp_min(1e-12)).clamp(0, 1)
    return coefficient * p + (1 - coefficient) * uniform


class CoverageSampler(MultiClipMotionCommand):
    """Preserve original raw-return bookkeeping and add separately versioned scores."""

    def __init__(self, cfg, env, *, coverage, max_reward):
        super().__init__(cfg, env)
        if self.library.num_clips != 1 or self.library.num_frames != 840:
            raise ValueError('HOI phase coverage is bound to the pinned 840-frame reference')
        if cfg.sampling_mode != 'return':
            raise ValueError('Coverage experiment requires return sampling')
        self.coverage, self.max_reward = coverage, max_reward
        self.bin_score = torch.ones(self.library.num_bins, device=self.device)
        self.bin_visits = torch.zeros(self.library.num_bins, device=self.device)
        self.ep_reached_frames = torch.zeros_like(self.ep_bins)
        self.reset_draws = torch.zeros(4, device=self.device, dtype=torch.long)
        self.last_hard_probabilities = torch.ones_like(self.bin_score) / self.library.num_bins
        self.last_reset_bin_probabilities = self.last_hard_probabilities.clone()
        self.metrics['normalized_score_min'] = torch.ones(self.num_envs, device=self.device)

    def _log_step_rewards(self, env_mask=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_mask is None else env_mask.nonzero().squeeze(-1)
        pos = self.ep_len[ids].clamp_max(self.max_ep_steps - 1)
        self.ep_reached_frames[ids, pos] = self.frame[ids]
        super()._log_step_rewards(env_mask)

    def _finalize_episodes(self, env_ids):
        lens = self.ep_len[env_ids]
        if self.coverage.normalized_hard_ratio and int(lens.sum()) > 0:
            T = int(lens.max())
            time = torch.arange(T, device=self.device)[None]
            valid = time < lens[:, None]
            rewards = self.ep_rewards[env_ids, :T].double() * valid
            gp = self._gamma_pow[:T]
            rtg = (rewards * gp).flip(1).cumsum(1).flip(1) / gp
            terminated = self._env.termination_manager.terminated[env_ids]
            truncated = ~terminated & ~self.clip_end[env_ids]
            if truncated.any():
                remaining_episode = (lens[:, None] - time).clamp_min(0)
                if self.bootstrap_fn is not None:
                    rtg += truncated[:, None] * self.cfg.gamma ** remaining_episode * self.bootstrap_fn(env_ids).double()[:, None]
                else:
                    valid &= ~(truncated[:, None] & (remaining_episode < self.cfg.min_remaining_steps))
            reached = self.ep_reached_frames[env_ids, :T]
            # These frames identify the already-earned reward. Include that reward
            # even at the final reached frame; early failures retain the full
            # natural horizon in the denominator.
            remaining_natural = self.library.last_frame_of(reached) - reached + 1
            upper = finite_horizon_upper(remaining_natural, self.cfg.gamma, self.max_reward)
            score = (rtg / upper)[valid].float()
            bins = self.ep_bins[env_ids, :T][valid]
            if not torch.isfinite(score).all():
                raise FloatingPointError('Nonfinite normalized return score')
            sums = torch.zeros_like(self.bin_score).index_add_(0, bins, score)
            counts = torch.zeros_like(self.bin_visits).index_add_(0, bins, torch.ones_like(score))
            touched = counts > 0
            self.bin_score[touched] = (1-self.cfg.ema_alpha)*self.bin_score[touched] + self.cfg.ema_alpha*sums[touched]/counts[touched]
            self.bin_visits += counts
            if score.numel():
                self.metrics['normalized_score_min'][:] = score.min()
        super()._finalize_episodes(env_ids)

    def _sample_frames(self, n):
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        c, lib = self.coverage, self.library
        draw = torch.rand(n, device=self.device)
        full = draw < c.full_start_ratio
        phase = (draw >= c.full_start_ratio) & (draw < c.full_start_ratio+c.phase_uniform_ratio)
        hard = (draw >= c.full_start_ratio+c.phase_uniform_ratio) & (draw < c.full_start_ratio+c.phase_uniform_ratio+c.normalized_hard_ratio)
        original = ~(full | phase | hard)
        result = torch.zeros(n, dtype=torch.long, device=self.device)
        if phase.any():
            bounds = torch.tensor([0,260,490,550,620,838], device=self.device)
            selected = torch.randint(5, (int(phase.sum()),), device=self.device)
            result[phase] = bounds[selected] + (torch.rand(len(selected), device=self.device) * (bounds[selected+1]-bounds[selected])).long()
        if hard.any():
            p = bounded_hard_probabilities(self.bin_score, self.bin_visits, c)
            self.last_hard_probabilities.copy_(p)
            bins = torch.multinomial(p, int(hard.sum()), replacement=True)
            frames = lib.bin_start[bins] + (torch.rand(len(bins), device=self.device) * (lib.bin_end[bins]-lib.bin_start[bins])).long()
            result[hard] = torch.minimum(frames, lib.last_frame_of(frames)-2)
        if original.any():
            result[original] = super()._sample_frames(int(original.sum()))
        self.reset_draws += torch.stack((full.sum(), phase.sum(), hard.sum(), original.sum()))
        # Report the mixture's probability entropy, including the frame-0 atom.
        p = torch.zeros_like(self.bin_score)
        p[0] = c.full_start_ratio
        bounds = [0,260,490,550,620,838]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            overlap = (torch.minimum(lib.bin_end, lib.bin_end.new_tensor(hi))
                       - torch.maximum(lib.bin_start, lib.bin_start.new_tensor(lo))).clamp_min(0)
            p += c.phase_uniform_ratio * overlap / (5*(hi-lo))
        if c.normalized_hard_ratio:
            self.last_hard_probabilities.copy_(bounded_hard_probabilities(self.bin_score, self.bin_visits, c))
            p += c.normalized_hard_ratio * self.last_hard_probabilities
        old_weight = max(0., 1-c.full_start_ratio-c.phase_uniform_ratio-c.normalized_hard_ratio)
        if old_weight:
            hard_p = torch.softmax(-self.cfg.softmax_temp*self.bin_return/self.cfg.g_max, 0)
            old_p = self.cfg.uniform_ratio/lib.num_bins + self.cfg.hard_ratio*hard_p + self.cfg.memory_ratio*self.bin_memory/self.bin_memory.sum()
            p += old_weight * old_p / old_p.sum()
        self.last_reset_bin_probabilities.copy_(p)
        self.metrics['sampling_entropy'][:] = -(p * p.clamp_min(1e-12).log()).sum()/math.log(lib.num_bins)
        return result


@torch.no_grad()
def coverage_metrics(trainer):
    sampler, recorder = trainer.command, trainer.recorder
    if not isinstance(sampler, CoverageSampler):
        return {}
    total = sampler.reset_draws.sum().clamp_min(1)
    result = {'reset/' + name: float(count/total) for name, count in zip(('full','phase','hard','original'), sampler.reset_draws)}
    result['hard_bin_probability_max'] = float(sampler.last_hard_probabilities.max())
    result['tail_bin_reset_probability'] = float(sampler.last_reset_bin_probabilities[-1])
    result['normalized_score_min'] = float(sampler.bin_score.min())
    valid = trainer.buffer.valid & trainer.buffer.fields['transition_valid']
    origins = trainer.buffer.frame - trainer.buffer.fields['episode_step']
    result['replay_from_frame0_fraction'] = float((valid & (origins == 0)).sum()/valid.sum().clamp_min(1))
    # Phases describe actually reached states and retained Replay, not resets alone.
    for name, lo, hi in (('approach',0,260),('carry',260,490),('place',490,550),('release',550,620),('return',620,840)):
        mask = valid & (trainer.buffer.frame >= lo) & (trainer.buffer.frame < hi)
        result[f'replay/{name}/fraction'] = float(mask.sum()/valid.sum().clamp_min(1))
        result[f'replay/{name}/from_frame0_fraction'] = float((mask & (origins == 0)).sum()/mask.sum().clamp_min(1))
    return result
