# Critic learning-rate comparison — explicitly approved 2026-11-14

The current run uses Actor/WM/Critic initial learning rates2e-4. At iteration349,
Critic loss reaches448.6768, mean value-64.6209 and mean TD target-60.2372, while
mean imagined reward is+0.0542. A frozen-snapshot diagnosis independently checks
TD(lambda) per trajectory and valid masks, with zero optimizer updates.
The failed stability evidence is preserved; finite values do not mean stable learning.

A separate implementation defect was found: the inherited PolicyTrainer.set_lr
assigns the Actor scheduled rate to BOTH optimizers. Therefore an explicit
critic_lr configuration is overwritten on the first scheduled update. The safe
interface fix is an HOI-local override retaining critic_lr/lr; Robot-only behavior
and the current equal-rate default remain unchanged. This fix does not itself
resolve the observed equal-rate instability.

Updated after the repository comparison; the user subsequently approved this exact scope.
Execution evidence is recorded in critic_lr_comparison/REPORT.md.

The original Robot-only run also used2e-4. New controlled runs show equal-rate
instability at E64/H32, E64/H16, WMstartup200 and E512/H16. The latter has bounded
H16 joint velocities in a frozen diagnostic but mean bootstrap contribution-117.37
against reward-only return+0.35. Learning rate remains a testable hypothesis,
not an established diagnosis. See repo_comparison/REPORT.md for complete evidence.

Approved experiment:

- Additional GPU occupancy budget: at most20 minutes beyond the original60 minutes.
  The original ledger is preserved; this is not a reset of its accounting.
- New scratch seed0,64 environments, WM/Actor batch256,H32,10 WM minibatches,
 50 internal WM-only updates, total target320000, max_hours0.22, checkpoint350.
  This matches longer_default_v6; change ONLY initial Critic lr2e-4→2e-5.
- Keep Actor/WM2e-4, original Adam/cosine schedule, Actor B/Critic B+/Joint WM,
  reward, reference, collision assets, solver50, tolerances and all guards.
- Reach approximately500 vector steps/134 Actor updates for a matched comparison,
  retain all intermediate logs/checkpoints, then strict same-config resume and play
  within the new20-minute limit. Never migrate optimizer/checkpoint configurations.
- Compare loss/value/TD target/gradient and predicted physical states, not only the
  final minibatch MSE. Verify replay, exact loading and real Actor play. Stop safely
  at the budget even if comparison is inconclusive.
- Do not change the default or promote a full-training configuration as part of
  this approval. Report the result first. No reference correction is requested.

Approved scratch command:

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train \
  --run-name critic_lr2e5_reviewed_v10 --log-root logs/hoi_validation_20261114 \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz \
  --policy-trainer.critic-lr 0.00002 \
  --schedule.max-hours 0.22 --schedule.checkpoint-interval 350
```

For exact resume, repeat ALL these training options and add an explicit checkpoint
path and a new run name. The only new behavioral parameter relative to the measured
longer_default_v6 run is critic_lr. The user has now explicitly authorized this command and the additional budget.

Historical automatic approval review rejected the earlier combined setter-fix/default-change action
because the Critic hyperparameter change was treated as a protected training
change requiring explicit user confirmation. No part of that rejected shell
command executed. The subsequent explicit user approval permits this bounded single-parameter experiment,
while default promotion remains outside this approval.

Completed evidence: [critic_lr_comparison/REPORT.md](critic_lr_comparison/REPORT.md).
At matched iteration500/134 Actor updates the Critic peak fell from109046.01 to14.8561;
strict resume reached614/180 updates, with last loss26.7817 and peak34.4825.
The final physical Actor failed at step39; this is numeric improvement in a single-seed
comparison, not established policy improvement or long-term stability. Extension charge:
1171.520160/1200 seconds. No default promotion or formal long training was performed.
