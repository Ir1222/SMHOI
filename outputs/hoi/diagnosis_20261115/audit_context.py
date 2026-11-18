from pathlib import Path
import json,hashlib,numpy as np,torch
from supermimic.hoi.training_scene import profile_manifest
from supermimic.envs.mdp.commands import MultiClipMotionCommandCfg
O=Path(__file__).resolve().parent;R=O.parents[2]
a=np.load(R/'outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz')
b=np.load('/home/han/pyx/SuperMimic-Reproduced/data/npz/HDMI_RoboOnly/hdmi.npz')
out={'reference_comparison':{},'reference_reset_geometry':[]}
for key in ['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']:
 d=np.abs(a[key]-b[key]);changed=np.flatnonzero(d.reshape(len(d),-1).max(1)>0)
 out['reference_comparison'][key]={'max_abs_difference':float(d.max()),'changed_frames':changed.tolist()}
g=json.load(open(R/'logs/hoi_refined_full_v3_continue/reset_geometry.json'))
for lo,hi in [(260,429),(430,490),(491,549)]:
 values=[]
 for row in g['frames']:
  if not lo<=row['frame']<=hi:continue
  contacts=[c for c in row['penetrating_contacts'] if ('box/' in c['geom1'] and ('hand' in c['geom2'] or 'wrist' in c['geom2'])) or ('box/' in c['geom2'] and ('hand' in c['geom1'] or 'wrist' in c['geom1']))]
  values.append((row['frame'],min([c['distance_m'] for c in contacts]+[0.])))
 worst=min(values,key=lambda x:x[1]);out['reference_reset_geometry'].append({'frames':[lo,hi],'any_hand_box_penetration_frames':sum(v<0 for f,v in values),'max_penetration_m':-worst[1],'worst_frame':worst[0]})
from scipy.spatial.transform import Rotation
m=profile_manifest('refined-single-body');wrist=[a['body_names'].tolist().index(side+'_wrist_yaw_link') for side in ['left','right']]
eefs=[];targets=[]
for h,j in enumerate(wrist):
 q=a['body_quat_w'][:,j];rot=Rotation.from_quat(q[:,[1,2,3,0]])
 eefs.append(a['body_pos_w'][:,j]+rot.apply(np.array(m['contact']['eef_offset_wrist_m'][h])))
 q=a['object_quat_w'];rot=Rotation.from_quat(q[:,[1,2,3,0]])
 targets.append(a['object_pos_w']+rot.apply(np.array(m['contact']['target_root_m'][h])))
dist=np.linalg.norm(np.stack(eefs,1)-np.stack(targets,1),axis=-1);on=a['object_contact']
out['reference_semantic_targets']={'on_frames':[int(np.flatnonzero(on)[0]),int(np.flatnonzero(on)[-1])],'mean_distance_LR_m':dist[on].mean(0).tolist(),'perfect_tracking_mean_proximity_on':float(np.exp(-dist[on]/.05).mean())}
(O/'context_audit.json').write_text(json.dumps(out,indent=2)+'\n')
files=[R/'logs/hoi_refined_full_v3_continue/config.json',Path('/home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/config.json'),R/'logs/hoi_refined_full_v3_continue/physical_diagnostics.json',R/'logs/hoi_refined_full_v3_continue/reset_geometry.json',R/'outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz',O/'eval_final/evaluation.json',O/'eval_final/trajectories.pt',O/'analyze_evidence.py',Path(__file__).resolve()]
files+=list((R/'logs/hoi_refined_full_v3_continue/tb').glob('events*'))+list(Path('/home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/tb').glob('events*'))
(O/'source_hashes.json').write_text(json.dumps({str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files},indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='reference_comparison'},indent=2))
