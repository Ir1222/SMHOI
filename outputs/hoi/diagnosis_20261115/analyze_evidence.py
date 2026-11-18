"""Recompute diagnosis tables and figures from immutable logs and frozen evaluation."""
from pathlib import Path
import csv, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from supermimic.data.motion_convert import load_g1_model
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import ReferenceClip
from supermimic.hoi.reward_reference import RewardReferenceCache
from supermimic.hoi.rewards import ProximityReward
from supermimic.hoi.tracking_reward import HOITrackingReward
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_scene import profile_manifest, CALIBRATION
from supermimic.hoi.contact_validation import actual_contact
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame
O=Path(__file__).resolve().parent
ROOT=O.parents[2]
tb=json.loads((O/'tb_scalars.json').read_text())
summary={'tb_tail20':{},'episodes':[], 'notes':['Tail20 means the final 20 logged points (1000 iterations), not 20 independent trials.', 'Physical episodes are deterministic regional diagnostics, not a success-rate benchmark.', 'Fz is the sum of measured hand-on-box forces; other contacts and acceleration matter.']}
for name,data in tb.items():
 summary['tb_tail20'][name]={t:float(np.mean([r['value'] for r in es[-20:]])) for t,es in data.items()}
saved=torch.load(ROOT/'logs/hoi_refined_full_v3_continue/hoi_0018350.pt',map_location='cpu',weights_only=True,mmap=True)
cfg=_restore_config(HOITrainConfig(),saved['config'])
robot=saved['runtime']['entity/robot'];limits=robot['soft_joint_pos_limits'][0].clone();q0=robot['default_joint_pos'][0].clone()
ref=ReferenceClip(cfg.reference);a=ref.arrays
fk=G1Kinematics(load_g1_model(),device='cpu')
heads=AnalyticHeads(fk,TRACKED_BODIES,ANCHOR_BODY,ROOT_BODY,limits,q0)
manifest=profile_manifest(cfg.profile)
prox=ProximityReward(fk,('left_wrist_yaw_link','right_wrist_yaw_link'),manifest['contact']['target_root_m'],manifest['contact']['eef_offset_wrist_m'],sigma_pos=cfg.reward.sigma_pos)
reward=HOITrackingReward(heads,prox,cfg.reward)
boxrefs=RewardReferenceCache(ref,dt=.02,device='cpu',dtype=torch.float32)
names=a['body_names'].tolist();idx=[names.index(n) for n in TRACKED_BODIES];root=names.index(ROOT_BODY)
cal=json.loads(CALIBRATION.read_text())
payload=torch.load(O/'eval_final/trajectories.pt',map_location='cpu',weights_only=True)
summary['asset']={'inertia':manifest['object']['inertia'],'geoms':manifest['object']['geoms'],'contact':manifest['contact']}
full=None
with torch.no_grad():
 for episode in payload['episodes']:
  start=episode['start_frame'];rs=episode['transitions'];frames=np.arange(start+1,start+len(rs)+1)
  states=torch.stack([r['next_state'] for r in rs]);actions=torch.stack([r['executed_action'] for r in rs]);prev=torch.stack([r['previous_clean_action'] for r in rs])
  arrays={k:torch.tensor(a[k][frames].copy()) for k in ('body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w')}
  robotref=ReferenceFrame(*(arrays[k][:,idx] for k in arrays),arrays['body_pos_w'][:,root],arrays['body_quat_w'][:,root])
  boxref=boxrefs.gather(torch.tensor(frames));terms=reward(states,actions,prev,robotref,boxref)
  measured=torch.stack([r['reward'] for r in rs]);torch.testing.assert_close(terms['total'],measured,atol=2e-6,rtol=2e-6)
  raw=torch.stack([r['force_raw_world'] for r in rs]);force=raw.sum(3).mean(1)
  actual=actual_contact(raw.numpy(),cal['thresholds_N_LR'],cal['occupancy_cutoffs_LR'])
  positions=states[:,:3].numpy();refpos=arrays['body_pos_w'][:,root].numpy();boxpos=states[:,71:74].numpy()
  rootxy=np.linalg.norm(positions[:,:2]-refpos[:,:2],axis=1);boxerr=np.linalg.norm(boxpos-a['object_pos_w'][frames],axis=1)
  distance=prox(states,boxref.contact)['distance'].numpy();force=force.numpy();fz=force[:,:,2].sum(1)
  vals=np.array([float(r['critic_value_start']) for r in rs]);ret=np.zeros(len(rs));g=0
  for i in range(len(rs)-1,-1,-1):g=float(measured[i])+cfg.policy_trainer.gamma*g;ret[i]=g
  rows=[]
  for i,f in enumerate(frames):
   row={'frame':int(f),'time_s':float(f*.02),'root_xy_error_m':float(rootxy[i]),'box_position_error_m':float(boxerr[i]),'box_root_z_m':float(boxpos[i,2]),'ref_box_root_z_m':float(a['object_pos_w'][f,2]),'root_speed_xy_m_s':float(states[i,36:38].norm()),'ref_root_speed_xy_m_s':float(arrays['body_lin_vel_w'][i,root,:2].norm()),'force_L_norm_N':float(np.linalg.norm(force[i,0])),'force_R_norm_N':float(np.linalg.norm(force[i,1])),'force_L_z_N':float(force[i,0,2]),'force_R_z_N':float(force[i,1,2]),'sum_hand_Fz_N':float(fz[i]),'eef_target_L_m':float(distance[i,0]),'eef_target_R_m':float(distance[i,1]),'bilateral_contact':bool(actual['bilateral'][i]),'desired_contact':bool(boxref.contact[i]),'critic_value':float(vals[i]),'measured_return':float(ret[i])}
   row.update({k:float(v[i]) for k,v in terms.items() if v.ndim==1})
   rows.append(row)
  with (O/f'physical_start{start}.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  phases=[]
  for lo,hi in [(1,259),(260,289),(290,349),(350,399),(400,429),(430,449),(450,549),(550,699),(700,839)]:
   use=[r for r in rows if lo<=r['frame']<=hi]
   if not use:continue
   keys=['root_xy_error_m','box_position_error_m','sum_hand_Fz_N','force_L_norm_N','force_R_norm_N','eef_target_L_m','eef_target_R_m','bilateral_contact','robot_positive','box_pos','box_total','proximity_weighted','motion_global_root_pos','total','root_speed_xy_m_s','ref_root_speed_xy_m_s']
   phases.append({'frames':[max(lo,start+1),min(hi,int(frames[-1]))],'n':len(use),**{k:float(np.mean([r[k] for r in use])) for k in keys}})
  summary['episodes'].append({'start_frame':start,'phases':phases,'final':rows[-1],'keyframes':[r for r in rows if r['frame'] in [260,290,320,350,375,400,425,430,433,435,440,450,490,549,550,600,700,800,839]],'reward_reconstruction_max_abs_error':float((terms['total']-measured).abs().max())})
  if start==0:full=(frames,states.numpy(),rows,force,refpos)
(O/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'hoi':'#bc4b32','robot':'#235789'}
fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
plots=[('policy/imag_r/motion_body_ori','Body orientation reward',False),('policy/imag_r/action_rate_l2','Action-rate penalty',False),('policy/critic_loss','Critic loss (different tasks)',True),('policy/imag_r/motion_global_root_pos','Global root position reward',False),('wm/online_nse_8step','8-step MSE (HOI: robot + box)',True),('train/episode_norm_return','Normalized return (different denominators)',False)]
for ax,(tag,title,log) in zip(axs.flat,plots):
 for name in ('robot','hoi'):
  es=tb[name][tag];x=np.array([r['step'] for r in es]);y=np.array([r['value'] for r in es]);
  ax.plot(x,y,color=colors[name],alpha=.22,lw=.65)
  smooth=np.convolve(y,np.ones(9)/9,mode='valid');ax.plot(x[4:-4],smooth,color=colors[name],label=name)
 if log:ax.set_yscale('log')
 ax.set_title(title);ax.set_xlabel('Cumulative control iteration');ax.grid(alpha=.15)
axs[0,0].legend();fig.suptitle('TensorBoard comparison: raw + 9-point mean; HOI resumes at 7000')
fig.savefig(O/'tensorboard_comparison.png',dpi=180);plt.close(fig)
frames,states,rows,force,refpos=full;t=frames*.02
fig,axs=plt.subplots(3,2,figsize=(14,10),layout='constrained')
def series(k):return np.array([r[k] for r in rows])
axs[0,0].plot(t,series('box_position_error_m'),label='Box position error',color=colors['hoi']);axs[0,0].plot(t,series('root_xy_error_m'),label='Robot root XY error',color=colors['robot']);axs[0,0].set_ylabel('m');axs[0,0].set_title('Tracking deteriorates before release')
axs[0,1].plot(t,series('box_root_z_m'),label='Actual box root',color=colors['hoi']);axs[0,1].plot(t,series('ref_box_root_z_m'),label='Reference box root',ls='--',color=colors['robot']);axs[0,1].set_ylabel('m');axs[0,1].set_title('Box height (root origin, not COM)')
axs[1,0].plot(t,series('sum_hand_Fz_N'),label='Sum hand-on-box Fz',color=colors['hoi']);axs[1,0].axhline(19.62,ls='--',color='#555',label='2 kg weight');axs[1,0].set_ylim(-10,65);axs[1,0].set_ylabel('N');axs[1,0].set_title('Hands carry load, then lose support')
axs[1,1].plot(t,series('eef_target_L_m')*100,label='Left EEF-target',color=colors['hoi']);axs[1,1].plot(t,series('eef_target_R_m')*100,label='Right EEF-target',color=colors['robot']);axs[1,1].set_ylim(0,60);axs[1,1].set_ylabel('cm (clipped at 60)');axs[1,1].set_title('Semantic targets drift within intended contact')
for k,label,c in [('robot_positive','Robot positive','#235789'),('box_total','Box total','#bc4b32'),('proximity_weighted','Proximity','#32936f'),('total','Total','#222')]:axs[2,0].plot(t,series(k),label=label,color=c,lw=1)
axs[2,0].set_title('Additive reward remains after dropping the box');axs[2,0].set_ylabel('Reward / control step')
axs[2,1].plot(t,series('critic_value'),label='Critic V(s)',color=colors['hoi']);axs[2,1].plot(t,series('measured_return'),label='Measured discounted return',color=colors['robot']);axs[2,1].set_title('Value calibration on this frozen episode')
for ax in axs.flat:
 ax.axvspan(5.2,10.98,color='#e6b85c',alpha=.12);ax.axvline(8.7,color='#999',ls=':',lw=1);ax.grid(alpha=.12);ax.set_xlabel('Reference time (s)');ax.legend(fontsize=8)
fig.suptitle('Frozen final checkpoint, start 0: 839 steps; no optimizer updates')
fig.savefig(O/'physical_failure_timeline.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for episode in summary['episodes']:
 s=episode['start_frame'];d=np.genfromtxt(O/f'physical_start{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
 for ax,k in zip(axs,['box_position_error_m','root_xy_error_m']):ax.plot(d['time_s'],d[k],label=f'Start frame {s}')
for ax,title in zip(axs,['Box position error','Robot global root XY error']):ax.set_title(title);ax.set_xlabel('Reference time (s)');ax.set_ylabel('m');ax.legend();ax.grid(alpha=.15)
fig.suptitle('Regional reset can hide accumulated error; start 490 is not a full-task success')
fig.savefig(O/'start_comparison.png',dpi=180);plt.close(fig)
print(json.dumps({'episodes':[{'start':e['start_frame'],'final_root_xy':e['final']['root_xy_error_m'],'final_box_error':e['final']['box_position_error_m']} for e in summary['episodes']],'output':str(O)}))
