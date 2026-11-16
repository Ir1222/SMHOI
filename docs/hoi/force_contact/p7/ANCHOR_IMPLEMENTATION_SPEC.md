# 2026-11-15 anchor feedback amendment

Authorization: the current user explicitly prioritizes robot global position and
heading, approves using the existing `anchor_obs` instead of a separate yaw input,
and asks to retain the reference unless modification is justified. This supersedes
the old plan's fixed no-anchor feature boundary for this experiment. The historical
Master Plan and its hash remain unchanged. Contact-force/label additions are a
separate requested research stage; this stage changes observation access only.

## Implemented contract

- Keep physical84 / canonical86 / joint WM input166-output82 / action29 and the
  current reference, physical assets, reward, TD(lambda), reset sampling unchanged.
- Default `anchor_obs=False` keeps v1 tensor layout. One `--env.anchor-obs` switch
  selects version `hoi-actor-b-critic-bplus-anchor-v2` and synchronizes imagination.
- At current frame f, calculate reference torso relative to actual torso using the
  original `anchor_relative_obs`: position3 and rotation6. This retains the global
  reference discrepancy while expressing it in local coordinates. It is not a
  heading-reanchored reference. No extra yaw scalar or yaw reward is added.
- Goal order: reference robot future680, current anchor9, object future150.
  Robot motion encoder remains680; anchor9 goes directly to the action decoder.
  Total goal839; Critic input1024; decoder1067 (1058 legacy columns + anchor9).
  The 18350-weight probe found all 32 robot latent channels above .9999 absolute
  value in the sampled states. Inserting anchor into that encoder gave an anchor
  weight gradient norm about 1.2e-10 while decoder gradient norm was about 2.14.
  The direct path preserves the same anchor definition and avoids this bottleneck;
  it is an HOI-specific wiring choice, not a claim of unchanged original architecture.
- Use the same current-frame anchor definition in physical execution and imagined
  rollouts. Keep the original optional anchor noise widths and unit scales.
- Report physical reached root XY/yaw and box position errors under
  `tracking_global/{all,contact_on,contact_off}/...`, including mean and p90.
  These parallel-world sampled diagnostics are not full-task success rates.

## Initialization and reproducibility

`--initialize-from` explicitly imports old HOI WM/Actor/Critic weights into this
anchor experiment. Zero new first-layer anchor columns preserve the initial
function. Fixed normalization, reference, physical scene and dependencies are
validated. Code/schema change is recorded in `initialization.json` and subsequent
checkpoints. Optimizers, Replay, sampling, RNG, counters and schedule start fresh;
normal WM startup remains mandatory. This is not resume and cannot be combined
with `--resume`. Full resume and playback retain strict source identity checks.

The source checkpoint and historical logs are never edited. Old checkpoints still
require their matching old source for exact resume/play; the new entry point is
explicit weight transfer. New anchor checkpoints use the new architecture and
can be resumed/played with matching source and configuration.

## Validation

`test_anchor_policy.py` checks shared-translation ambiguity, yaw observability,
every live imagined state's physical-goal parity (including clip tails), Actor
and Critic gradients, exact-function weight transfer, invalid buffers and strict
old-layout rejection. Existing feature/checkpoint/lifecycle tests protect v1.
`scripts/hoi/validate_anchor.py` checks the actual 18350 checkpoint with two physical
worlds for 16 steps, BPTT without optimizer updates, and new-checkpoint restore.
Passing these establishes software connectivity, not successful carry/place.

## Subsequent contact stage

HDMI Eq.1-2 gates each hand's proximity-times-force reward by the reference contact
intent. It does not directly supervise a reference force trajectory or compare
two binary label vectors. For this box, keep left/right actual contacts separate;
the reference currently supplies a shared binary intent. Both actual labels must
be checked against that intent, with pick/carry/release phase-specific reporting.
An averaged two-hand reward alone can hide loss of one hand; evaluate minimum or
product aggregation separately. Contact occurrence, adequate support, and slip
are distinct measurements. Do not interpret the detection threshold as a support
force target or copy a force threshold across simulators uncalibrated.

In differentiable imagined training, real force cannot simply be read from a
sensor at a predicted state. A force/contact estimator trained on action-aligned
physical data needs held-out contact-switch and action-response validation before
its output becomes an Actor reward. Reference intent and actual contact feedback
are separate Actor inputs; measured binary feedback needs matched imagined
semantics. Hard contact labels/sparse success alone supply no pathwise derivative.
Success/failure boundaries and phase coverage must be added consistently to real
and imagined paths, then measured with frame-0 complete-task evaluation.

Sources: [HDMI §III-B.3](https://arxiv.org/html/2509.16757v3#S3.SS2.SSS3),
[local diagnosis](../../../../outputs/hoi/diagnosis_20261115/REPORT.md).
