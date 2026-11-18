"""Opt-in failure-window enrichment with an unchanged uniform sampling floor."""
import math

import torch


def validate_failure_ratio(ratio):
    if not math.isfinite(ratio) or not 0 <= ratio <= .25:
        raise ValueError('WM failure-window ratio must be finite and between 0 and .25')


@torch.no_grad()
def sample_failure_windows(buffer, n, k, ratio):
    validate_failure_ratio(ratio)
    if n < 1:
        raise ValueError('Positive WM minibatch size required')
    eligible=buffer.window_mask(k)
    failure=eligible & buffer._rolled(buffer.fields['physical_failure'],k-1)
    rare=failure.flatten().nonzero().flatten()
    quota=min(int(n*ratio),len(rare))
    # Uniform component retains the original replacement semantics. The extra
    # quota has distinct windows, but may overlap draws from the uniform part.
    env,row=buffer._sample_from_mask(eligible,n-quota)
    if quota:
        selected=rare[torch.randperm(len(rare),device=rare.device)[:quota]]
        env=torch.cat((env,selected//buffer.T));row=torch.cat((row,selected%buffer.T))
    batch=buffer._gather_windows(env,row,k)
    scalar=lambda x:torch.tensor(float(x),device=buffer.device)
    batch['wm_sampling_requested_fraction']=scalar(ratio)
    batch['wm_sampling_quota_fraction']=scalar(quota/n)
    batch['wm_sampling_failure_pool']=scalar(len(rare))
    batch['wm_sampling_window_pool']=eligible.sum().float()
    return batch
