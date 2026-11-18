"""Keep temporary Actor-step weights distinct from trained nominal policies."""
from copy import deepcopy
import math


def checkpoint_intervention(saved,args):
    value=saved.get('diagnostic_intervention')
    if value is None:return None
    if (saved.get('artifact_kind')!='evaluation weights' or
        value.get('kind')!='fraction of one rolled-back Actor Adam proposal' or
        value.get('committed_training_updates')!=0 or value.get('full_resume_allowed') is not False):
        raise ValueError('Unsupported diagnostic checkpoint intervention')
    scale=value.get('scale');origin=value.get('source_checkpoint_sha256','')
    if not isinstance(scale,(int,float)) or not math.isfinite(scale) or not 0<=scale<=1:
        raise ValueError('Invalid diagnostic Actor-step scale')
    if len(origin)!=64 or any(c not in '0123456789abcdef' for c in origin):
        raise ValueError('Diagnostic origin SHA256 required')
    if (args.dataset_role!='evaluation' or args.teacher_checkpoint or
        args.diagnostic_action_noise_std is not None or args.scenario_file):
        raise ValueError('Actor-step diagnostic requires isolated nominal evaluation')
    return {'protocol':'fixed-start-actor-step-probe-v1','checkpoint_intervention':deepcopy(value),
            'scope':'Temporary parameter-step intervention; not a trained candidate or full resume state.'}
