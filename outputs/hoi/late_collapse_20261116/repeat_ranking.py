"""Repeat fixed-Replay model-ranking probe with distinct sampled batches."""
import json
from dataclasses import replace
import torch
from frozen_compare import OUT,BASE,load,measure
from supermimic.hoi.play import _restore_config
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard

def main():
    d=load(10000);cfg=_restore_config(HOITrainConfig(),d['config']);del d
    cfg=replace(cfg,log_root=OUT,run_name='rank_repeat_runtime',resume=BASE/'hoi_0010000.pt',initialize_from=None,check_only=True)
    results=[]
    models={i:load(i)['models'] for i in [10000,19600]}
    with SolverGuard() as guard:
        t=HOITrainer(cfg,guard)
        try:
            before=dict(t.learning_safety.steps)
            for seed in [20261117,20261118,20261119]:
                torch.manual_seed(seed);start=t.buffer.sample_starts(1024,10)
                for w in [10000,19600]:
                    t.wm.load_state_dict(models[w]['wm'])
                    for a in [10000,19600]:
                        t.policy.load_state_dict(models[a]['policy'])
                        for c in [10000,19600]:
                            t.critic.load_state_dict(models[c]['critic'])
                            m=measure(t,start)
                            results.append({'seed':seed,'wm':w,'actor':a,'critic':c,
                              **{k:m[k] for k in ['J','immediate_discounted','critic_tail','tail_fraction_of_J']}})
                print('FINISHED seed',seed,flush=True)
            assert t.learning_safety.steps==before and t.iteration==10000
            (OUT/'ranking_repeats.json').write_text(json.dumps({'common_start_source_iteration':10000,'batch_size':1024,
               'optimizer_updates':0,'physical_steps':0,'records':results},indent=2)+'\n')
        finally:t.close()

if __name__=='__main__':main()
