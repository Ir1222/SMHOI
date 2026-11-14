# Repository comparison and learning diagnosis (continuation)

User asked to compare the successful hdmi_robot_only run in SuperMimic-Reproduced
with SMHOI, resolve reset penetration concerns and diagnose Critic loss. Same
cumulative3600s GPU budget; prior charge964.842638889s. No protected changes or
learning-rate approval are inferred from a diagnostic question. Disk is now40GB.
This is an experiment record, not a new high-level plan.

Hypothesis: SMHOI changed Robot geometry/reset or double-added world translations.
CPU models built from each repository/venv reproduce identical ground penetration
(frame0 12.2356mm, max24.7182mm), all840frames, native robot geometry and30 bodies/
30 joints/29 actuator parameters identical. GPU static support origins in64world
checkpoint agree with CPU+one origin to4.18e-7m. Reject this regression hypothesis.
Original reset clamps soft joint limits; this motion is already within limits,
so the reset implementation difference has no material effect.

The raw Robot NPZ is the original reference's exact source. Refined IK changes
59 pose frames and61 velocity frames around430–490. Adding the fixed Box creates
hand overlap up to50.7489mm; refinement reduces the global max to44.1007mm but
worsens some individual frames (460:25.6216->38.1253mm). Refinement report explicitly
says physical contact/collision validation was not performed. Keep all NPZ/assets.

Old actual trained Actor, checkpoint12000, completes839 control intervals without
failure. Initial foot12.236mm drops below0.467mm by control10. 1mm remains a
reporting band, not an asserted universal soft-contact validity threshold.
Raw substeps, forces/overflow and maxima stay visible; no thresholds are changed.
An initial JSON Path serialization error is retained as original_actor_play FAIL;
the corrected experiment is original_actor_play_fixed.

Critic LR is2e-4 in both repositories. Old run has4096 worlds, WM batch2048,
Actor batch4096, replay1000 and noise/randomization; HOI short runs use64/256/256/
256 with noise/randomization off and a different approved task/architecture.
A frozen350 snapshot reproduces correct TD(lambda), but reward-only mean target
is-.1194 while value bootstrap contributes-50.8282. H32 imagined joint velocity
max697.82rad/s versus real Replay13.8624; previous-action feature max162.99.
This supports early WM/Actor/value extrapolation feedback, not proof that LR is
wrong or a unique causal attribution. No parameter update in this diagnosis.

Controlled next measurements:
- longer_default_v6: new scratch, identical initial2e-4/H32/64/batch256, original
 320000 schedule target; max_hours.22 and checkpoint350. Determine whether the
 early spike recovers or persists, keeping all failures.
- If justified by this run, a new H16 scratch control at the same learning rates
 and other model/training parameters. Horizon changes are already authorized;
 no target/reward/clipping/algorithm change. Compare same optimizer progress,
 frozen prediction and physical play; reduced loss alone is insufficient to
 promote a candidate because the return target distribution also changes.
- Diagnose reset relaxation under the actual scratch Actor at0/155/406/453/460,
 no optimizer steps and no use of diagnostic data as a training prerequisite.


longer_default_v6 finished500 steps, WM1840/Actor134/Critic2680, charge814.019s.
Critic loss max109046.0, final12894.8, mean value-765.69. No algorithm/numerical
exception, but clear learning-stability FAIL. Keep all snapshots350/500.

horizon16_v7 also failed the stability hypothesis: by419 loss127504.5,
mean value-640.98, Actor preclip gradient1831.67. Checkpoint350 retained. Explicit
operator SIGINT after~499.65s is recorded separately; do not describe returncode-2
as a native solver failure. H16 is NOT promoted. Shorter horizon alone is not a fix.

reset_actor_dynamics: all five unchanged reset frames step with scratch Actor,
zero updates and original guard. Hand overlap at406/453/460 clears by control5,
but453 later has18.067mm re-contact overlap around.52s. Peak measured native
hand force79.83/141.40/163.08N. Initial relaxation is not stable grasp evidence.
This is diagnostic interaction only, never an offline training prerequisite.

Next controlled hypothesis: insufficient learned WM accuracy before enabling
BPTT. wm_start200_v8 increases ONLY internal WM startup updates50->200,
retains H32,64env,batch256, all initial LR2e-4, algorithms/reward/reference/assets.
New scratch; max_hours.10, checkpoint600, original schedule target320000. Reserve
budget for strict same-config resume so enough Actor/Critic updates are observed.
This startup-count experiment is within the existing user authorization; no
protected learning-rate experiment has been approved or run.

## Final controlled comparisons

- H16 stopped intentionally after loss127504.55; final logged iteration484/loss20750.83, checkpoint350 preserved. Not a native crash.
- WMstartup200 completed650/44Actor updates: peak112217.35 then final13.96. Insufficient to establish stable recovery; not promoted.
- E512/B512/H16 reduces WM nominal reuse to original16 slots/new transition. Scratch275, strict resumes425 and575;44→104→164 Actor updates. Loss maximum0.576→51.118→753.558, last719.526. Hypothesis that larger data alone resolves instability rejected for this run.
- Exact restore573tensors/608014568bytes; all106163 eligible replay windows audited. GPU continuation is not bitwise reproducible.
- New Actor play42steps then robot_failure. Frozen WM robot8 MSE0.16725 vsprior0.80922; Box8 error8.296mm vsprior2.723mm. No policy/task improvement claim.
- Frozen512 TD decomposition reward+0.3505/bootstrap-117.3654, H16 end maxjointvelocity3.988rad/s: bootstrap instability persists without the previous extreme H32 velocity.
- Related regression tests10passed; currentsrc unchanged. Fullready=false. No lowerLR, reference/asset/reward/algorithm edits, or fulltrain/push executed.
- Ledger3493.679236seconds cumulative;106.320764seconds left, insufficient for another matched training comparison. Next proposed controlled Critic2e-5 trial requires20additionalminutes and explicit protected-parameter approval.
