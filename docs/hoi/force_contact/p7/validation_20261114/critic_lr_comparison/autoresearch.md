# Approved Critic-LR comparison

Baseline: longer_default_v6, seed0/E64/B256/H32, WMstartup50, all LR2e-4, 500steps/134Actor updates; peakCritic109046.01, final12894.80.

Hypothesis: reducing only Critic initial LR to2e-5 stabilizes value self-bootstrap sufficiently to improve real policy learning. This is unproven; finite/smaller loss alone is not success.

Keep Actor/WM2e-4, approved networks/reward/reference/assets, solver50 and native loop/optimizers. No default promotion. New scratch experiment, strict same-config resume, physics play.

User explicitly approved at most1200additional GPU-process seconds after3493.679236charged seconds. Conservative cumulative cap4693.679236, originalledger retained.

Operational fix required for bounded strict resume: SIGINT/SIGTERM only request stop; shared Trainer.run completes current control/update interval and saves normally. Test actual signals during WM update and verify Actor/Critic finish, handlers restored and checkpoint reloadable. Unexpected exceptions retain existing failure semantics. No training-config migration.

Source/archive and Master Plan SHA are updated before any comparison training; older snapshots remain strictly tied to their archived source/Plan.

## Result before experiment launch

Blocked at construction:42manifest sources under missing sibling repository.6tests passed/4source-missing failures;2additionalCPU signal tests passed. Found18same-hash files,24still unavailable; wrong-version files rejected. Required remotecommit404. No criticLR experiment or default promotion. Addedbudget13.278584s charged,1186.721416s remains. SeeREPORT/source_recovery_v10.json.

## Runtime dependency correction and actual scratch start

User explicitly instructed not to restore deleted historical repository and to start. Added named runtime manifest loader: exact56-source historical manifest bytes retained, actualnativeG1XML/constants and trackingcfg verified, reference/Box/support/calibration/modelidentity checks unchanged. Historical fullaudit stays strict and unavailable, runtime records NOT_RECHECKED_AT_RUNTIME. No asset or reference change.

19tests passed, including realSIGINT/SIGTERM afterWM and beforeActor/Critic completion, complete snapshot reload, rejected runtime source tampering and original Robot regression.64world checkonly:all17physical/dependency/policy/nativefingerprints equal longer_default_v6. Only training parameter difference is critic_lr2e-4→2e-5. Source identity a46a7c8c00fbd54538f0fde7e072dfa83ef3694f108d8a8eca61b006211adad6.

Started critic_lr2e5_v11 fromscratch with sameE64/B256/H32, max_hours0.22/checkpoint350. Additionalbudget still counts previous source-blocked tests; no reset.

350checkpoint complete:WM1240/Actor74/Critic1480. CPUreadback actualActorLR0.00019999906715041115 andCritic1.9999906715041112e-05; ratio0.09999999999999999. One-off exactPythonfloat equality check was corrected to1e-12 relative tolerance, with actualvalues retained. This verifies the scheduled ratio rather than only configuration text.

## Matched500step scratch result

SameWM1840/Actor134/Critic2680 updates. BaselineCritic peak109046.0078/last12894.7998 vs2e-5 peak14.8561/last13.7791. Meanvalue-765.6892→1.98362, meanTDtarget-764.7540→1.41259, actorpreclipgrad242.4974→1.23572. OnlineWM8weightedcomponent0.208989→0.081065. CPUaudit14343eligiblewindows,16182retainedtransitions,alltemporal/optimizerchecksPASS. Doesnotestablishgeometry/task/longtermstability.

Scratchnormalexit500,826.304569s,GPU2464MiB,RSS3663756KiB. Strictsameconfigresume startedfrom500; never changedmax_hours,totaliterations,batch,horizon,rewardorLR. Will requestgracefulSIGTERM atcompleteboundarywithinremainingbudget.

## Final resume/play and decision

GracefulSIGTERM resumed500→614,normalexit0,WM2300/Actor180/Critic3600. LastCritic26.78167/peak34.48248,meanvalue0.23127,target-0.00292.573tensor restore bitwise equal;nativeGPU continuation notbitwise deterministic.14232Replaywindows auditedPASS. TDdouble independent recurrence maxerror1.96157e-5 passedrelative/absolute1e-5.

Frozenreward-onlymean+0.45391/bootstrapmean-0.04176;bootstraprange[-62.26,25.56],H32jointvelocitymax50.65vsreal15.16. Thusmeanimprovementdoesnotestablishcalibration/longtermstability.

RealActorplay350→53stepsfailure;614→39stepsfailure. FinalBox8error12.211mmvsprior2.761mm;RobotMSE0.21223vsprior1.91449. Nopolicy/taskimprovementclaim.

Decision:keepengineeringdependency/safestopfixes andsinglevariableevidence;donotpromoteLRdefault. Fullreadyfalse. Additional1171.520160/1200seconds,total4665.199397seconds. Remaining28.479840seconds insufficientforanothermeaningfultrainingcomparison.
