"""Join declared noisy episodes to identical-checkpoint nominal controls."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import torch

root=Path('/home/han/pyx/SMHOI');out=root/'outputs/hoi/stability_20261116'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify_same_models(control,probe):
    if control['checkpoint_sha256']==probe['checkpoint_sha256']:
        return {'same_file_sha256':True}
    compact=Path(probe['checkpoint']);assert digest(compact)==probe['checkpoint_sha256']
    full=Path(control['checkpoint']);archive=Path(str(full)+'.zst')
    metadata=json.loads(archive.with_suffix('.archive.json').read_text())
    assert metadata['sha256']==control['checkpoint_sha256'] and metadata['roundtrip_verified']
    with tempfile.TemporaryDirectory(prefix='hoi_noise_model_audit_',dir='/tmp') as tmp:
        restored=Path(tmp)/'full.pt'
        subprocess.run(['zstd','-q','-d',str(archive),'-o',str(restored)],check=True)
        with restored.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
        assert actual==control['checkpoint_sha256']
        a=torch.load(restored,map_location='cpu',weights_only=True,mmap=True)
        b=torch.load(compact,map_location='cpu',weights_only=True,mmap=True)
        for key in ('identity','features','optimizer_steps','config'):
            assert a[key]==b[key],key
        assert a['models'].keys()==b['models'].keys()
        counts={}
        for name,values in a['models'].items():
            assert values.keys()==b['models'][name].keys()
            for key,value in values.items():
                other=b['models'][name][key]
                assert value.dtype==other.dtype and value.shape==other.shape and torch.equal(value,other),(name,key)
            counts[name]=len(values)
        del a,b
    return {'same_file_sha256':False,'full_sha256_verified':actual,'compact_sha256_verified':probe['checkpoint_sha256'],
            'identical_model_tensor_counts':counts,'identity_features_optimizer_counters_config_identical':True,
            'meaning':'Same frozen models in full-state versus compact envelopes; archives untouched.'}

def row(path):
    d=json.loads(path.read_text());assert d['dataset_role']=='evaluation'
    assert not any(d['optimizer_updates_during_evaluation'].values())
    assert len(d['episodes'])==1
    e=d['episodes'][0];m=e['tracking'];assert e['start_frame']==0
    values={'steps':e['steps'],'end_reason':e['end_reason'],'task_success':e['task_success'],
        'tracking_gate':m['tracking_gate_pass'],'bilateral_recall':e['contact_bilateral']['recall'],
        'root_mean_m':m['all']['root_xy_m']['mean'],'root_p95_m':m['all']['root_xy_m']['p95'],
        'box_mean_m':m['all']['box_position_m']['mean'],'box_p95_m':m['all']['box_position_m']['p95'],
        'box_final_m':m['final_box_error_m']}
    return d,{'evaluation':str(path.relative_to(root)),'evaluation_sha256':digest(path),'checkpoint_sha256':d['checkpoint_sha256'],**values}

pairs=[]
for name,label in [('v1_c1_mc_fork_seed0_u500','mc'),('c1_fork_seed0_u500','c1')]:
    for seed in (0,1):
        control,c=row(out/name/f'actor_0002284_seed{seed}'/'evaluation.json')
        probe,p=row(out/f'noise_probe_{label}_std01_seed{seed}'/'evaluation.json')
        assert control['collection_policy']=={'action_noise_std':0.,'obs_noise':False}
        assert probe['collection_policy']=={'action_noise_std':.1,'obs_noise':False}
        assert control['protocol']=='fixed-start-v1' and probe['protocol']=='fixed-start-action-noise-probe-v1'
        assert control['seed']==probe['seed']==seed
        identity_audit=verify_same_models(control,probe)
        assert probe['model_state_unchanged'] and not probe['policy_intervention']['automatic_promotion']
        pairs.append({'model':name,'seed':seed,'control':c,'noisy_probe':p,'measured_action_noise':probe['measured_action_noise'],'model_identity_audit':identity_audit})
result={'pairs':pairs,'new_physical_steps':sum(p['noisy_probe']['steps'] for p in pairs),'optimizer_updates':0,
    'scope':'Same frozen checkpoint and nominal initial state, two action-noise realizations per model. Existing noise-free controls reused. Not independent training seeds, not an estimate of robust success, not continuously changing training Actors.','automatic_promotion':False}
assert result['new_physical_steps']<=3356
(out/'FROZEN_NOISE_DIAGNOSTIC_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# 固定Actor的动作噪声对照','',result['scope'],'',
       '|模型 / seed|执行噪声std|步数 / 任务|双手召回|Root mean / p95 cm|Box mean / p95 / final cm|',
       '|---|---:|---|---:|---:|---:|']
for pair in pairs:
    label='MC' if pair['model'].startswith('v1') else 'C1'
    for key,std in [('control',0),('noisy_probe',.1)]:
        r=pair[key];lines.append(f"|{label} / {pair['seed']}|{std}|{r['steps']} / {r['task_success']}|{100*r['bilateral_recall']:.2f}%|{100*r['root_mean_m']:.2f} / {100*r['root_p95_m']:.2f}|{100*r['box_mean_m']:.2f} / {100*r['box_p95_m']:.2f} / {100*r['box_final_m']:.2f}|")
lines+=['',f"新增物理步{result['new_physical_steps']}，优化步0；四条均逐张量确认WM/Actor/Critic未变，执行噪声实际统计及SHA见 [JSON](FROZEN_NOISE_DIAGNOSTIC_RESULTS.json)。这些轨迹单列，不参与名义最佳模型表或Critic训练。",'']
(out/'FROZEN_NOISE_DIAGNOSTIC.md').write_text('\n'.join(lines))
print(json.dumps(result))
