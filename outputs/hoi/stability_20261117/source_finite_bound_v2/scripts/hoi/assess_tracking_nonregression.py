"""Apply frozen secondary tracking limits without changing tracking-v1 scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def assess(episode, protocol):
    complete = episode['start_frame']==0 and episode['steps']==839 and episode['end_reason']=='clip_end'
    tracking = episode.get('tracking')
    if not complete or tracking is None:
        return {'assessable':False,'pass':False,'reason':'Incomplete frame0 trajectory or missing measured tracking'}
    violations=[]
    for metric, values in protocol['limits'].items():
        for statistic, limit in values.items():
            actual=tracking['all'][metric][statistic]
            if not math.isfinite(actual): raise ValueError('Nonfinite physical metric')
            if actual>limit:
                violations.append({'metric':metric,'statistic':statistic,'actual':actual,'limit':limit})
    passed=not violations
    return {'assessable':True,'pass':passed,'violations':violations,
            'tracking_v1_pass':tracking['tracking_gate_pass'],
            'combined_tracking_pass':passed and tracking['tracking_gate_pass']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--protocol',type=Path,default=Path('docs/hoi/tracking_nonregression_20261117.json'))
    p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();raw=args.protocol.read_bytes();protocol=json.loads(raw)
    reports=[]
    for path in args.evaluations:
        data=json.loads(path.read_text())
        if data.get('dataset_role','evaluation')!='evaluation':raise ValueError('Training trajectories are not acceptance evidence')
        reports.append({'evaluation':str(path),'evaluation_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'episodes':[{'scenario':e.get('scenario'),**assess(e,protocol)}
                                    for e in data['episodes'] if e['start_frame']==0]})
    result={'protocol':protocol['protocol'],'protocol_sha256':hashlib.sha256(raw).hexdigest(),'reports':reports,
            'scope':'Secondary physical tracking check only. Multi-seed success rates, perturbation outcomes and long-run stability remain separate requirements.'}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'evaluations':len(reports),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
