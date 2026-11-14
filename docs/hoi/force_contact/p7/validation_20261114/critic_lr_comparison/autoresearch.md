# Approved Critic-LR comparison

Baseline: longer_default_v6, seed0/E64/B256/H32, WMstartup50, all LR2e-4, 500steps/134Actor updates; peakCritic109046.01, final12894.80.

Hypothesis: reducing only Critic initial LR to2e-5 stabilizes value self-bootstrap sufficiently to improve real policy learning. This is unproven; finite/smaller loss alone is not success.

Keep Actor/WM2e-4, approved networks/reward/reference/assets, solver50 and native loop/optimizers. No default promotion. New scratch experiment, strict same-config resume, physics play.

User explicitly approved at most1200additional GPU-process seconds after3493.679236charged seconds. Conservative cumulative cap4693.679236, originalledger retained.

Operational fix required for bounded strict resume: SIGINT/SIGTERM only request stop; shared Trainer.run completes current control/update interval and saves normally. Test actual signals during WM update and verify Actor/Critic finish, handlers restored and checkpoint reloadable. Unexpected exceptions retain existing failure semantics. No training-config migration.

Source/archive and Master Plan SHA are updated before any comparison training; older snapshots remain strictly tied to their archived source/Plan.

## Result before experiment launch

Blocked at construction:42manifest sources under missing sibling repository.6tests passed/4source-missing failures;2additionalCPU signal tests passed. Found18same-hash files,24still unavailable; wrong-version files rejected. Required remotecommit404. No criticLR experiment or default promotion. Addedbudget13.278584s charged,1186.721416s remains. SeeREPORT/source_recovery_v10.json.
