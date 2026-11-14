# Autonomous training experiment record

Budget: 21600 additional seconds; old ledger retained. Baseline commit 23f2d25.

H1: eager learner synchronization and per-tensor checks dominate training time. Measure E512/Bwm256/Bactor512/H32/LRcritic2e-5 before equivalent batching of checks. Preserve all-world overflow, nonfinite rejection, reference/asset identities and learning equations.

Fixed diagnostic start frames: 0, 200, 350, 430, 490, 650, 800. Only frame0 is full-task evaluation. New trajectories are not fitted before prediction evaluation. Compare actual learning at matching updates and comparable budgets; compiler warmup reported separately.

Promote only measured candidates. Failures, configuration, counters and checksums are retained. Final result distinguishes executable/configuration validation from demonstrated learning and carrying success.

## H1 implementation and initial evidence

Changes: aggregate finite checks into one host decision per device; retain every parameter/state tensor and detect gradients during backward through a multi-gradient hook. Reuse the same reached-state wrist pose and detached diagnostics instead of repeating full FK. Resolve the MuJoCo hinge enum outside the numerical path. No reward, target, architecture or physics change.

CPU checks: 38 passed, 1 CUDA prerequisite skipped, in performance_cpu.xml. An initial constructor used Tensor.index as list.index; CPU tests caught it and the mapping was corrected to construction-time integer lists.

Real E512/WM256/Actor512/H32/LRcritic2e-5 comparison at iteration300: previous 50-step sim/WM/policy times 4.5/19.7/86.3s; optimized 3.6/20.3/51.5s. About 40% less policy-update time and 1.47x throughput across these timers. Original and optimized trajectories are not bitwise identical (native GPU physics); numerical and gradient parity tested independently. Full timing-budget process completion pending at this record.

Baseline fixed-start evaluation retained in logs/hoi_autoresearch_20261114/eval_baseline512. Frame0 survived68 intervals, no task success. All seven predeclared starts are retained, including poor mid-motion results.

User clarified: explain each modification beforehand, automatically commit verified groups, deliver commands/config/results in README_HOI.md. User permits fixing problems autonomously and stopping early if evidence justifies a stable version. Storage after cleanup: about95GiB free.

## H2 dynamic compilation — rejected

Attempt: dynamic=True for the HOI imagination and feature adapters to handle shrinking active batches. CUDA FP32 parity failed before numerical comparison: Inductor reward kernel launch returned CUDA_ERROR_INVALID_VALUE / cuPointerGetAttribute. Charged 271.936 seconds; no optimizer updates. Full trace retained in logs/hoi_autoresearch_20261114/compile_cuda_parity_v1.log and failed source archived in source_compile_dynamic_failed.tar.gz. Reverted the dynamic compilation change; no silent eager fallback and no tolerance relaxation. Final candidate remains compile=None pending any separately successful experiment.

Keep: deadline wrapper reserves its checkpoint grace inside the authorized cumulative budget. CPU signal test passed. Evaluation now records measured hand contact alongside return, survival and frozen WM errors; fixed starts unchanged.

H3: E2048/WM1024/Actor2048/H32, critic LR2e-5, other learning settings unchanged. Maintain original normalized WM/Actor training-to-collection ratios while increasing actual data throughput. First sustained candidate, not yet promoted. Reserve at least3600 seconds for final validation.

CPU learning-contract regression: initial41 passed/1 failed/3 skipped; failure was the scratch lifecycle test mock bypassing HOITrainer.__init__ and lacking stop_signal. Set stop_signal=None in that mock, with no production change. Rerun42 passed/3 CUDA skipped/4 Inductor deselected in9.26s. Initial and corrected JUnit records retained.

## H3 enlarged H32 run — stopped for value feedback

E2048/WM1024/Actor2048/H32/critic2e-5 stopped normally at447 (113 Actor updates), 518.296s charged, checkpoint1.772GB. Replay exhaustive audit passed453331 windows. Critic loss grew from0.37 at329 to peak13.23 by424; full frozen TD minimum-131.42 versus reward-only minimum-1.98. Real frame0 play34 steps, return3.422; not promoted. Fixed moving-Box prediction improved relative to prior, but stationary segments still worse. Full value and physical results preserved in value_sustained2048 and eval_sustained2048.

H4 candidate: E4096/WM2048/Actor4096/H16, Actor LR1e-4, Critic LR2e-6, WM LR2e-4, WM bootstrap200 updates. Joint intervention to reduce model extrapolation and value-feedback speed while increasing data throughput; no single-variable causal claim. Keep original rewards, TD(lambda), gamma, architecture, physics and fixed evaluations. Add per-update valid value/target min/max, returning the exact inherited TD batch unchanged; source of H3 archived before edit.

H4 instrumentation validation: CPU28 passed/4 CUDA skipped; real GPU lifecycle23 passed (signal during update, complete resume, original Robot entry point, finite gradients and FK diagnostics),18.77s pytest /21.414s charged. H4 uses max_hours3 and checkpoint_interval1000; the outer authorized experiment limit controls measurement duration without changing the final resume contract.

## H4 first checkpoint and WM-only compile probe

E4096 H16 stopped normally at1009 after checkpoint1000,731.998s charged. Snapshot3.323GB, save2.8s, peak total GPU16316MiB. Steady50-step sim/WM/policy4.1/18.3/25.5s (~1.0it/s). At1000 frame0 survived66 intervals; frame490 regional diagnostic80 intervals and34 bilateral-contact intervals; no full-task success. Frozen stationary Box errors remain worse than the zero-residual prior. Continue sustained training; not yet promote.

WM Inductor real-Replay probe:2048 rows,8-step loss, identical trained weights/batch, zero optimizer/physical updates. Compiled path executes10 graphs; steady forward/backward~0.0277s versus eager~0.0798s. However fixed FP32 atol=rtol=2e-5 fails four gradient tensors, worst abs2.7713e-4 and relative-L2~1.38e-4. These are small measured floating-point differences, not proof the compiler's training is invalid, but they do not pass this experiment's predeclared equivalence gate. Keep eager for the candidate; preserve failure rather than widen tolerance. v1 charged44.782s; v2 adds full failure/timing evidence and charged15.285s. No source or training configuration change from this probe.

Original comparison read directly from SuperMimic-Reproduced/logs/hdmi_robot_only: max_hours=None; TensorBoard final logged12650steps/5044updates at1.0164h. Last sim/WM/policy seconds per vector step~0.0207/0.0945/0.1625. Original LAFAN1 README max_hours3 is a stopping budget, not a claim that320000steps or this HOI task converge within3h.

## H4 sustained outcome — rejected for policy regression

Strict resume chain1009→2006→2542,801 total Actor updates. Moderate Critic MSE did not imply learned success. Fixed frame0 survival66→53→30 intervals, returns7.889→5.969→1.784 at1000/2000/2542. Final other starts [200:25,350:35,430:34,490:21,650:29,800:20]; all kept. At2542 frozen TD target mean2.5007, reward-only mean0.00169, bootstrap contribution2.4990. Imagined H16 joint-velocity abs p9918.94/max37.49rad/s; actual Replay p9919.91/max87.58rad/s. Numerical bounds alone miss the physical policy collapse. H4 is NOT promoted. Fixed Box stationary errors also remain worse than the prior. Source unchanged; exact snapshots and failure trajectories retained.

H5 candidate: sameE4096/WM2048/Actor4096/H16/WMbootstrap200/WMlr2e-4, but ActorLR=CriticLR=2e-5. The preceding Actor/Critic LR ratio50 could allow Actor changes to outpace value fitting; this is a hypothesis, not established causality. Reduce Actor5x and increase Critic10x to test balanced slower policy learning with an adapting WM. Scratch start required by the unchanged strict config contract. Fixed eval protocol/targets/reward/physics unchanged.

## H5 intermediate evidence — retain for longer training

At matching184 Actor updates (iteration1000), fixed frame0 survived62 intervals (return7.451), and frame490 survived all349 remaining intervals (return21.538). This regional completion was NOT task success: Box mean tracking error0.456m. At584 updates/iteration2000, frame0 survived66 (return8.461); frame490 again completed349, return30.910 and Box mean tracking error0.178m. Fixed8-step Box errors by starts [0,200,350,430,490,650,800] at2000 were [6.22,10.32,14.37,21.29,13.65,4.47,6.17]mm; prior [1.83,2.66,181.05,142.75,36.24,2.94,3.49]mm. Improvement is mixed across stationary segments; no full-carry claim.

H5 complete save/strict-resume chain1022→2069 preserved. Retain balanced rates for substantially longer training. No additional source, objective, evaluation or physics change. Continue source ca7f3a1; latest documentation commits do not alter checkpoint source identity.

## H5 iteration4000 — mixed physical results, continue

At1384 Actor updates, frame0 survival77 (return9.880), versus66/8.461 at2000. All seven survival counts [77,64,34,36,349,45,39]. Frame490 still reachesclip_end but Box mean tracking error regresses0.178→0.553m and return30.910→22.065; NOT task success. Fixed8-step Box errors [5.92,10.88,16.11,26.07,18.22,8.83,4.80]mm. Stationary predictions remain worse than the zero-residual prior. Keep this regression visible. No numerical collapse: latest Critic loss~0.18, meanvalue/target~4.2; online WM nse8~0.02. Strict-resume2 completed normally at4017, charged1894.464s; eval27.476s. Continue unchanged source/config from4017 for longer evidence, rather than promoting on boundedloss.

## Monitor SIGTERM recovery

The external command session for balanced4096_h16_resume3 exited143 while its separately launched training child remained live. No training numerical failure was observed. Explicitly sent SIGINT to that verified child, confirmed complete checkpoint4147 and process exit. Recovered144.504174s from original start to observed exit, conservatively including observation delay; child exit code and peak resources are unavailable and recordednull, not fabricated. Added wrapper SIGINT/SIGTERM handlers that request cooperative child shutdown, wait within reserved grace and write the ledger before returning128+signal. CPU real-subprocess tests3 passed (deadline, SIGINT, SIGTERM), monitor_signal_cpu.xml. No training source/config change.

Recovered4147 full CPU audit passed945319 eligible8-step windows and1039304 transitions. Every Adam parameter step matched WM16430/Actor1443/Critic28860; terminal/bootstrap identities passed. This checks Replay/state integrity, not geometric or task validity. Evidence: recovered4147_replay_audit.json.

Additional post-hoc CPU Box diagnostic (does not replace predeclared metrics): constant-gravity point-mass baseline uses actualg=-9.81, physicsdt0.005/control0.02, p=p0+v0*t+0.5*g*t*(t+dt). It ignores action, contact, support and rotation-induced root-origin motion; every fixed region retained. At4000,8-step baseline/WM errors atframe350:151.60/16.11mm, frame430:176.16/26.07mm; model prediction improvement is not explained by this simple unconditioned gravity rule alone. This does not establish action-gradient accuracy or carrying ability. On stationary regions zero-residual prior remains stronger than WM; gravity baseline is expected to perform poorly there. Evidenceballistic_4000.json; actual model gravity confirmed in identity.json.

Sampling diagnostic at4147: all outgoing frames0..838 represented, but first50 frames are0.6547% of retained Replay transitions and final interval11.0643%. Exact next return-sampler bin probabilities2.9888% versus27.7570%, using unchanged50/40/10 mix,temp25,Gmax18 and savedmemory. Natural clip-end return is shorter, so this distribution is not solely a difficulty measurement. Replay occupancy is NOT asserted to equal Actor eligible-start distribution. Original Robot Replay capacity1000/episode20s versusHOI256/16.8s. Possible follow-up is a same-parameter uniform-reset scratch comparison if6000 fixed evaluation still lacks progress; no change yet and all hard evaluation regions retained.

## H5 iteration6000 — no sustained physical improvement

At2184 Actor updates, fixed survival [76,49,39,34,101,35,39]; frame0 return9.518 versus9.880 at4000. Frame490 regressed349→101 intervals, return6.753, Box trackingmean0.509m. Fixed8-step Box errors [2.54,15.09,24.46,39.81,22.02,9.23,5.60]mm. No full-task success. Frozen TD mean3.822, reward-only0.423, bootstrap3.399; target range[-1.831,11.518]. ImaginedH16 joint-speedabs p992.800/max12.316 versusrealReplay4.070/18.686. Numeric bounds are improved versusH3/H4, but physical policy is not reliably improving; do not promote H5 as final stable.

Real-GPU wrapper signal validation: after complete checkpoint6000, explicitly sentSIGTERM to verified wrapper. Handler stopped child normally(returncode0), saved6017, recorded1823.469809s and stop_signal15; outerexit143 is intentional. Fixedeval20.360462s, valuediagnostic12.227764s.

H6: sameH5 E4096/WM2048/Actor4096/H16/ActorLR=CriticLR2e-5/bootstrap200, only reset sampling return→uniform. New scratch rununiform4096_h16. Motivated by exact reset-bin asymmetry2.99% early versus27.76% final and stagnant frame0/regressing regional performance; causal improvement not yet proven. All referenceframes and the fixed seven evaluation starts retained. First compare at matching1000/2000 checkpoints; reserve final validation time.

## H6 matched1000/2000 and action-response diagnostic

Uniformreset at184 Actor updates: survival[66,66,33,31,92,46,39],frame0return7.567. At584updates: [66,57,33,34,349,45,39],frame0return8.402,frame490return29.658/Boxtracking0.171m. Compared toH5 at584updates(frame0=66,frame490349/30.910/0.178m), no clear physical advantage. Fixed8-step Boxerrors at2000 [6.91,9.69,18.28,32.70,16.19,5.24,6.96]mm. Uniform is not promoted on these results.

New post-hoc controlled response diagnostic: restore same complete checkpoint before3branches; repeat baseline8steps twice, then add signed0.05 clean-action offsets to14arm joints for8steps. Reuse the baseline input RNG at every physical step so differing reset counts do not alter noise. No optimization. All4096initialstates bitwiseequal; repeatexecutedactions exactlyequal; perturbed-executed delta error1.08e-7. At8steps,3878worlds remain beforeanyreset; actualcontact+resolved-response subset188 (predeclared descriptive signal>0.1mm and>3xrepeatnoise). ActualBoxresponse mean2.2826mm, predicted0.6321mm, responseerror2.4103mm, repeatnoise0.01855mm, cosine0.0517. Error is worse than zero-response baseline2.2826mm. This is finite-intervention evidence of weak local Box-action response; does not itself establish a global gradient theorem or define a new task pass criterion. Add a Robot-joint positive control before attributing this solely to Box. Allgroups/results retained. Diagnostic charged17.31255s.

Robot positive control (same3branches, no newtraining):8-step all29jointresponse0.05827rad/error0.01293rad/cosine0.97065; armresponse0.05777rad/error0.01086rad/cosine0.97874. Robot-root response0.598mm/error0.522mm/cosine0.583. Box contact+resolved subset185:actual2.267mm/error2.396mm/cosine0.0473. Repeat native differences slightly change subset185 versus188, retained honestly. This supports a specifically weak Box response compared with direct joint actuation. v2charged17.323175s; includes full reached/predicted states for future same-data comparisons.

H7 hypothesis: keep H6uniform reset and all architecture/objectives/LRs/E4096/B2048/4096/H16/bootstrap200, only raise real action-noise std0.1→0.2. More independent action excitation may improve the small Box-response signal relative to prediction error. This is an empirical hypothesis, not a guaranteed remedy; evaluations keep noiseoff and all fixedstarts. Freeze H6v2native action branches as an additional response validation set (never train on them). Scratch required, no weighttransfer.

## Conversation-interruption lifecycle hardening

After user status/TensorBoard messages, the unified-exec session fornoise02resume1 became unavailable and the monitor disappeared while the child survived. Verified its identity, sentSIGINT, saved1217, verified exit, conservatively reconciled226.922661s (child exit code/peak resources unknown). Added Linux parent-deathSIGINT through a separateexec shim (no threadedpreexec_fn), SIGHUP forwarding, monitorPID metadata, and refusal to launch when any preceding command is unaccounted. Final realCPUsubprocess suite5passed; timeout/SIGINT/SIGTERM/SIGHUP and monitorSIGKILL save path+unaccounted relaunch guard. Next long launches use detached session for the budget monitor itself, with existing cumulative cap and child lifetime binding intact. No training source/learning change.

## H7 matched2000 and original Actor isolation

Noise0.2/uniform at584Actor updates: seven fixed survival[67,65,34,33,96,45,39],frame0return8.197 andframe490return6.255. Fixed8-stepBox mm[3.780,5.469,21.129,35.200,21.170,4.284,3.807]. Compared withH6 at584updates[66,57,33,34,349,45,39], no clear physical improvement; not promoted. Strictresume2 stopped normally at2012,charged878.075800s; eval21.395689s.

User asks why originalhdmiRobot converges in1h while HOI Robot still fails. New isolation evaluates unchanged original12kActor in actual HOIscene via exactRobot930/680 input slices, unchangedreference/assets/thresholds,0optimizerupdates. v1andv2both839stepsclip_end. v2Robot reward79.09697 versusoriginalscene79.01689; meanrootpositionerror0.07490m,trackedbodypositionerror0.08537m. Boxfinalerror2.85199m,5contactintervals: no carrying success. v1 incorrectly named per-geometry force magnitudes asLRforces; v2 uses calibrated net-force aggregation and adds explicitRobottrackingerrors. Both rawruns preserved. Charged36.681059s+45.812936s. This supports scene/interface feasibility for the oldActor and focuses investigation on newjoint learning, not a universal no-bugs guarantee. OriginalActor22state tensors remain bitwiseunchanged.

H8hypothesis: H5return/noise0.1/E4096/B2048/4096/H16/bootstrap200 but ActorLR=CriticLR=2e-4, matching original common rate instead ofH5one-tenth. Scratch required; no oldRobot weighttransfer. Testwhether stability-oriented lowrates contribute to slow learning; preserveallobjectives/thresholds/physics andfixed7starts. Keep orstop basedon matchedphysicaleval andvaluefeedback, not presumed superiority.

## H8 first checkpoint, earlier Robot control, gradient attribution

H8eval1000/184Actor:survival[56,62,34,34,87,46,39],frame0return6.5755;fixedBox8mm[12.738,16.465,47.365,68.360,27.149,16.697,12.139]. Noearlyimprovement. Stoppednormally1562charged1352.056258s,strictresume1nowrunning. UserrequestsautonomouschecksaftermeaningfullearningandcompletionofbothRobot/HOItracking; aim~4500/1584Actorupdates,matchingoriginalRobot4000,withremaining21600sbudgetcap.

OriginalRobot4000checkpointcontains1584updates;playedunchangedinHOI839steps,butRobotreturn55.6335,meanrooterror0.5045m/bodyerror0.5587m. Thisisnotperfecttrackingandstrengthensneedforpositionmetricsbesidessurvival. Charged45.838647s.

FrozenH5/6000gradientdiagnosticbatch256seed2026:productionrewardtermscapturedwithautograd,noreimplementedreward/TD. NormsRobot1.3389,regularization3.5572,Box0.1857,proximity0.0321,Criticbootstrap12.0230,total11.4277;cos(total,Robot)=.05415,cos(total,bootstrap)=.94595. Gradientlinearityrelativeerror.00024911retained. Nooptimization/physics,Actorstateunchanged. Thisisonebatchbeforeclipping/Adam,notcausalproof. V1toolpassedrealGPUexecutionandruff. Charged20.393386s. NeedreplicateandinspectactualAdamdirectionanddirectprevious-actionCriticpathbeforedrawingstrongconclusions.

CPU-only Robot trajectory metrics added without changing existing evaluation/thresholds. On saved H5/6000 frame0:76steps,meanrooterror.15823m,max.64530m,bodymean.13118m,jointRMSEmean.28348rad. H8/1000:56steps,meanroot.16786m,max.63545m,bodymean.16372m. Full-episode means differ in duration; first20 is explicitlypost-hoc, no success criterion. AnalyticFK checked against nativeMuJoCo onfirst/middle/last states of all7episodes inbothruns,42states,maxerrors3.942e-7m/3.417e-7m. NoGPUinitialized,optimizerorphysicssteps.

H8checkpoint2000 CPU collection/history parity:4096worlds,4423680observationvalues. Rebuilt current recorded histories using production HOIObservationAdapter and savedphysicalstates/cleanpreviousactions/xi; nativeactionoffset exactlymatchesdefaultjointpositions. Robot930featuresbitwiseequal(max0),Object150max9.5367e-7,existingatol/rtol2e-6passed. Lateststate/actionexactlymatcheslaststoredhistory. This checks allcurrentworld histories, not everyReplay samplingpath orfuturelearnedrollout. NoGPUinitialized/optimization/physics. Evidenceobservation_parity_originalrates_2000.json.

Frozen action-response cross-model comparison remains UNVALIDATED. Source-model reproduction failed the pre-existing atol=rtol=2e-6 gate (977/344064 entries, max abs0.0001514554), so no comparison result was accepted. Separate unchanged-weight TF32 false/true probes also failed to reproduce the original predictions at that gate. Floating-point/kernel behavior is only a possible explanation; no definitive cause identified. Keep both diagnostic scripts and failed evidence for investigation; they do not change production training, model selection or evaluation thresholds. Whole processes charged8.160176s+9.196875s in the ledger.

Additional CPU Robot errors on saved physical evaluations: H5/2000 frame0 survives66, rootmean0.18751m/bodymean0.16198m; H5/4000 survives77, rootmean0.15035m/bodymean0.13663m. H6uniform/2000 survives66, rootmean0.19000m/bodymean0.16400m. All seven starts retained. These means cover different durations and are not standalone rankings or a new success threshold.

## H8 matched4500 milestone — survival improves, tracking remains incomplete

Automatic watcher stopped at1584Actorupdates; complete4500snapshot saved, childexit0, monitorstop_signal15, charged3178.148008s. Fixed2000/4000/4500 evaluations all use unchanged seven starts/noiseoff/seed2026 and fixed held-out physical trajectories. Survival at2000 [55,639,33,33,51,47,39],4000 [297,74,88,108,100,189,39],4500 [247,536,489,372,349,189,39]. Frame0 returns4.748/28.483/24.394. These are NOT successful Robot tracking: rootmean at4000/4500 is2.298/1.677m and full-task fails before contact. At4500 moving-region Boxmean1.895/1.241/.714/.623m at200/350/430/490. Preserve regressions, allstarts and unequal episode lengths. Retain for sustainedlearning toward6000, not promote as stable/fullready.

Optional physical value calibration validated on allthreeGPUevaluations; no training target change. Frame0 initialV/actualdiscountedreturn2000:8.293/3.786,4000:12.243/10.775,4500:12.854/10.575. At4500meanstatewisebias+3.339. Not independent IID samples or a proof of invalid gradients.

Gradientv2 uses frozen productionrollout/reward and a read-only hypothetical nextAdam direction including savedmoments, originalglobalnorm+valueclipping. CPUtwoindependent tests passed(diagnostic_cpu.xml). RealGPU H5/6000seed2026,H8/4500seed2026and2027passed; no optimization or physics. H8 local derivatives in two256start batches: Criticbootstrap+.040455/+.033180, Robot−.0000303/+.0002279, Box−.0002202/−.0000419. Directprevious-actionCriticpath contributes+.006260/+.006682, so it is not the entire contribution. No causal ablation or global success inference. A CPU attempt to assert equalv1/v2 H5sampledstates failed: samecheckpoint/seed/env_id but some sampledframes differ by1. Actualstarts saved+hashed; do NOT treat seed alone as a bitwise batch identity. Reports correctly retain separate batches; descriptive wording now saysrecordedbatch.

H8/4500 nativeactionresponse:3983validworldsafter8steps;149contact+resolved samples actualBoxresponse1.3037mm/error1.4526mm/cos−.0838. Worse than zeroresponsebaseline on this subset, so Boxcontrolquality remains unproven. Robotjointresponse.06196rad/error.00955/cos.98446; armcos.99359. These sample distributions differ fromH6; not a fixed cross-model ranking.

Finalconfiguration strictload check4500passed573tensors/3322898152bytes bitwise, no differences. Subsequent repeated native8stepcontinuations can diverge(maxactioncomponent.26277,qposcomponent.04705,qvelcomponent3.18061); restoration does not guarantee laterGPUtrajectory identity. CPUReplayaudit979969windows/1043750transitions andeveryAdamstep passed. Resume2usesidenticalconfig/source from4500 and targets~6000/2184Actor with1900soutercap+120sgraceinside21600total.

CPU actual-trajectory signal diagnostic: original global-anchor-position reward usesdt*w=.01,sigma=.3m. H8/4000 and4500 frame0 measuredanchor meanerror2.294/1.672m; fraction of reachedstates with normalizedpositionreward<1e-4 is65.99%/59.92%. FullXY/height/error/reward plots retain the entire failedtrajectory andreference. Exactproductionreward and autograd spatialderivative independently checked, maxdifferences9.313e-10 and5.588e-9. This threshold describes attenuation only, not taskacceptance. Spatialgradient is not Actor/WMgradient; thisshared originalreward form cannot alone explainHOIversusRobot learningdifference. Initialplot/source archivedunderlogs/tracking_signal_cpu_v1 beforeformatting/addingindependentproductioncheck; finalvalidatedscript/reportcommitted. NoCUDA/physics/optimizersteps.

User prioritizes Robottracking and asks whether rewardweights explain the gap. Added CPU reconstruction of exactproductionHOIreward on allsaved4500fixedepisodes, sourcecheckpointsoftlimits/defaultjointpositions, pinnedmanifesttargets andsameBoxderivativecache; clean/executedactionsidenticalunderconfirmedzeroevalnoise, previousactionscheckedagainsthistory. Scalar totals match savedphysicalreward(frame0max2.235e-8; allsevenstartsmax2.980e-8). Frame0/247steps Robotpositive10.67481,regularization−1.08640,Box14.80556,proximity0,total24.39397. Boxstaticbeforecontactgetsnearmax.05994perstep(.06max),~60.7%total; globalRobotpositiononly.64424cumulative. This is factualrewardallocation, not proof of reward-weight causality or actiongradients. NeedconsistentActor/Criticdefinitioniflaterchangingweights. Currenttrainingunchanged; optionalRobot-subtermgradientdiagnosticaddedbutGPUvalidationpending6000pause.

## H8 at6000 and final bounded continuation

Resume2 stoppednormally6000/2184Actor,charged1676.159140s. Fixed7startsurvival[702,639,489,409,349,189,39],frame0return57.6009. Robotrootmean.99640m/bodymean.96883m,orientationmean1.6084rad; Boxmean1.293m. Otherregionsreachingclip_enddoesNOTestablishtracking. Frame0realdiscountedreturn12.4208 versusinitialvalue13.7397; meanstatewisebias+2.189. Allfailuresretained. Moreupdatesimprovesbalance/survival butRobotdriftandHOIcontrolremainunresolved.

Robot-subtermgradientoptionpassedrealGPU: globalpos/globalori/bodypos/bodyori/linvel/angvelnorms .010916/.067089/.066311/.265023/.099579/.213552; aggregateRobot.465868,Box.036928,proximity.016287,Criticbootstrap1.669146. Robotcomponents sum to originalRobotobjective under unchanged2e-6scalarcheck. HypotheticalAdamdirectionRobot−.002686 versusbootstrap+.040033 onthis256startbatch; notcausalweightablation. H8/6000physicalrewardallocation:Robotpositive34.8744,regularization−1.79845,Box24.5250,proximity1.095e-6,total57.6009. Referencecontact290intervals buttinyproximity; globaldriftpreventsusefulcontactguidance.

One-line recipe nowusesoriginalequalActor/Critic2e-4 (v3runname),selectedasmeasuredcontinuationcandidate, NOTfull-trainready. FullREADMEGPUtest3passedincludingnative2worldconstructwithtraining/oldweightsloadingforbidden;charged7.149396s. Sourceproductionunchanged. Finalstrictcontinuationfrom6000targets~7000withouterlimit1108.790624s and120sgraceinsidebudget, reserving~350sforfinalphysicalevaluations/restore.

H8common-prefixposthoccomparison usesfirst247intervals, the shortestfullrecordedframe0episode among4000/4500/6000, withoutdroppingtheirfullepisodes: anchorerror1.80525/1.67247/.28110m. Normalizedglobalpositionreward.21805/.26083/.57150. This demonstrates partialphysicalpositionimprovementwithinthatsharedprefix withunchangedrewardweights, so rewardweightsalonearenotestablishedasthesolecause. Full6000trajectory stillfails702with~1mmeanrooterrorand1.293mBoxerror. Productionreward/autograd checks repeatedon6000physicalstatespassed; noGPU/optimization/physics. Newwrappertrainingcontractexactlymatchesallimmutableconfigfields oftheactual6000run, readme_contract_6000.json.

## Final bounded delivery — iteration7000, 2026-11-15

H8 strict final continuation completed normally at7000/2584 Actor updates. Fixed frame0 first839/clip_end and repeat769/robot_failure; both regional starts [200,350,430,490,650,800] reach their respective clip ends. Rootmean0.7525/0.6446m versus original12k0.0749m. Real improvement, still not comparable to converged Robot-only. Common first247 anchor errors4000/4500/6000/7000=1.805/1.672/.281/.182m. Full trajectories and repeat retained. No stop based solely on one trajectory regression.

Both final frame0 runs have zero actual contact over290 reference-contact intervals; Boxmean1.547/1.428m. Regional490 contactTP59/FN0 does not establish grasp/carry. Final Box response on375 contact+resolved worlds: actual3.601mm/error3.222mm/cos.396; Robot-jointcos.977. Different checkpoint initial distributions are not controlled cross-model comparisons. Fixed-data Box8-step errors[4.168,12.091,64.291,44.537,37.303,6.445,4.454]mm; not uniformly improving.

Final573tensor/3322898152byte exact restore PASS; later native GPU continuation differs. FullReplay978874windows/1043607transitions and allAdamcounts PASS. README recipe fullcontract equals actual7000snapshot; three realGPU README tests already passed. Finalprediction/physical evaluation twice, restore, response checks all complete without optimization.

Budget21507.785005771788/21600seconds,66completedGPUcommands. H8trainingchain7299.041102799121seconds; cumulative experiments are not a single six-hour model. Freeze current runnable continuation candidate; joint Robot/Object tracking goal remains incomplete. SeeREPORT.md andSESSION_STATE.json. No furtherGPU training started; no reward/TD/physics changes; no push.
