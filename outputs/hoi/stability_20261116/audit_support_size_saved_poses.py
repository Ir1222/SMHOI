"""CPU fixed-pose geometry audit, not a dynamics or policy intervention."""
import copy,json,sys
from pathlib import Path
import numpy as np
import torch,mujoco
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/hoi'))
from diagnose_placement import geometry_model,pose_metrics
from supermimic.hoi.training_scene import profile_manifest

out=Path(__file__).resolve().parent
paths=[out/'baseline_eval_5000_seed2/evaluation.json',out/'baseline_eval_10000_seed1/evaluation.json',out/'baseline_eval_10000_seed2/evaluation.json',out/'c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json',out/'s3_c1_frozen_starts_fork_seed0_u500/actor_0002034_seed0/evaluation.json',out/'s3_c1_frozen_starts_fork_seed0_u500/actor_0002284_seed0/evaluation.json']
variants={'original_20x20cm':(.1,.1),'box_equal_18x34cm':(.09,.17),'width_preserved_20x34cm':(.1,.17),'square_34x34cm':(.17,.17)}
result={'scope':'Only destination support1 XY half sizes changed in in-memory CPU geometry. Saved physical box poses fixed; no dynamics integration, policy update, asset edit or claim of rollout improvement. COM projection inside the table rectangle alone does not prove stable contact.','physical_steps':0,'optimizer_updates':0,'episodes':[]}
for path in paths:
 if not path.exists():raise FileNotFoundError(path)
 report=json.loads(path.read_text());ep=report['episodes'][0]
 if not ep.get('tracking') or not ep['tracking'].get('placement'):raise ValueError('Missing scored placement: '+str(path))
 payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
 assert payload['source_checkpoint_sha256']==report['checkpoint_sha256']
 rows=payload['episodes'][0]['transitions'][-50:]
 states=torch.stack([r['next_state'] for r in rows]).double().numpy()
 cfg=json.loads(path.with_name('config.json').read_text());measurements={}
 for label,sizes in variants.items():
  manifest=copy.deepcopy(profile_manifest(cfg['profile']))
  target=next(s for s in manifest['supports'] if s['name']=='support1')
  target['geom']['size'][:2]=sizes
  model=geometry_model(manifest);data=mujoco.MjData(model)
  measured=[pose_metrics(model,data,manifest,s[71:74],s[74:78],target) for s in states]
  margins=np.array([m['com_margin_min_m'] for m in measured]);dist=np.array([m['box_support_signed_distance_m'] for m in measured])
  measurements[label]={'full_xy_m':list(2*np.array(sizes)),'min_COM_projection_margin_m':float(margins.min()),'all_tail_COM_projections_inside':bool((margins>=0).all()),'min_signed_distance_m':float(dist.min()),'max_signed_distance_m':float(dist.max())}
 assert abs(measurements['original_20x20cm']['min_COM_projection_margin_m']-ep['tracking']['placement']['min_com_margin_m'])<1e-6
 result['episodes'].append({'evaluation':str(path),'source_actor_updates':report['source_actor_updates'],'final_box_error_m':ep['tracking']['final_box_error_m'],'original_task_success':ep['task_success'],'static_geometry':measurements})
(out/'SUPPORT_SIZE_STATIC_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
for e in result['episodes']:
 print(Path(e['evaluation']).parent.name,{k:round(v['min_COM_projection_margin_m'],4) for k,v in e['static_geometry'].items()})
