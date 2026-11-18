"""Render recorded physical states on the verified native scene; no control steps."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch

from supermimic.hoi.play import PlayConfig,load_play_source,validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--label',default='Recorded physical policy rollout')
    p.add_argument('--stride',type=int,default=2)
    p.add_argument('--preview-only',action='store_true')
    args=p.parse_args()
    if args.stride<1 or 50%args.stride:
        p.error('Stride must divide the recorded 50 Hz control rate')
    report=json.loads(args.evaluation.read_text())
    payload=torch.load(args.evaluation.parent/'trajectories.pt',map_location='cpu',weights_only=True)
    if payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
        raise ValueError('Saved poses/evaluation checkpoint differs')
    if sum(e['start_frame']==args.start for e in payload['episodes'])!=1:
        raise ValueError('Select an evaluation containing exactly one episode at the requested start')
    episode=next(e for e in payload['episodes'] if e['start_frame']==args.start)
    measured=next(e for e in report['episodes'] if e['start_frame']==args.start)
    checkpoint=Path(report['checkpoint'])
    cfg,saved=load_play_source(PlayConfig(checkpoint,args.output/'runtime'))
    if sha256(checkpoint)!=report['checkpoint_sha256'] or payload['reference_sha256']!=saved['identity']['reference_sha256']:
        raise ValueError('Trajectory/source identity mismatch')
    args.output.mkdir(exist_ok=False,parents=True)
    states=torch.stack([episode['transitions'][0]['state'],*[r['next_state'] for r in episode['transitions']]]).numpy()
    width,height=800,600
    with SolverGuard() as guard:
        trainer=HOITrainer(cfg,guard)
        renderer=encoder=None
        try:
            validate_play_identity(saved,trainer.identity)
            model=trainer.env.raw.sim.mj_model; io=trainer.recorder.io
            model.vis.global_.offwidth=max(width,model.vis.global_.offwidth)
            model.vis.global_.offheight=max(height,model.vis.global_.offheight)
            data=mujoco.MjData(model)
            renderer=mujoco.Renderer(model,height=height,width=width)
            camera=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
            camera.lookat[:]=[.65,-.35,.85];camera.distance=4.8
            camera.azimuth=125;camera.elevation=-22
            options=mujoco.MjvOption();mujoco.mjv_defaultOption(options)
            font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
            indices=list(range(0,len(states),args.stride))
            if indices[-1]!=len(states)-1:indices.append(len(states)-1)
            if args.preview_only:indices=[0,min(400,len(states)-1),len(states)-1]
            else:
                encoder=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo',
                    '-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(50//args.stride),
                    '-i','pipe:0','-an','-c:v','libx264','-crf','20','-preset','fast',
                    '-pix_fmt','yuv420p',str(args.output/'rollout.mp4')],stdin=subprocess.PIPE)
            reference=trainer.recorder.cache.states.cpu().numpy()
            for index in indices:
                state=states[index]; frame=args.start+index
                data.qpos[io.robot_q.cpu().numpy()]=state[:36]
                data.qpos[io.box_q.cpu().numpy()]=state[71:78]
                data.qvel[io.robot_v.cpu().numpy()]=state[36:71]
                data.qvel[io.box_v.cpu().numpy()]=state[78:84]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera,scene_option=options)
                picture=Image.fromarray(renderer.render()); draw=ImageDraw.Draw(picture)
                draw.rectangle((0,0,width,83),fill=(17,24,39))
                root_error=np.linalg.norm(state[:2]-reference[frame,:2])
                box_error=np.linalg.norm(state[71:74]-reference[frame,71:74])
                draw.text((16,9),args.label,font=font,fill='white')
                draw.text((16,34),f'frame {frame}/839   Root XY {100*root_error:.1f} cm   Box {100*box_error:.1f} cm',font=font,fill=(201,218,235))
                draw.text((16,58),'Saved physical trajectory | no resimulation',font=font,fill=(155,179,203))
                if index==len(states)-1:
                    draw.rectangle((0,height-42,width,height),fill=(17,24,39))
                    draw.text((16,height-32),'Recorded ending: '+measured['end_reason'],font=font,fill='white')
                if args.preview_only or index in (0,len(states)-1):
                    picture.save(args.output/f'frame_{frame:04d}.png')
                if encoder is not None:
                    encoder.stdin.write(np.asarray(picture).tobytes())
            if encoder is not None:
                encoder.stdin.close()
                if encoder.wait(timeout=60):raise RuntimeError('ffmpeg failed')
            assert not any(trainer.learning_safety.steps.values())
            result={'evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),
                    'checkpoint_sha256':report['checkpoint_sha256'],'pose_frames':len(states),
                    'rendered_frames':len(indices),'control_steps':0,'optimizer_updates':0,
                    'camera':{'lookat':camera.lookat.tolist(),'distance':camera.distance,
                              'azimuth':camera.azimuth,'elevation':camera.elevation},
                    'meaning':'Display of saved physical poses on the matching native scene; no new physical trajectory.'}
            (args.output/'render.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result),flush=True)
        finally:
            if encoder is not None and encoder.poll() is None:
                if encoder.stdin and not encoder.stdin.closed:encoder.stdin.close()
                encoder.terminate();encoder.wait(timeout=10)
            if renderer is not None:renderer.close()
            trainer.close()


if __name__=='__main__':
    main()
