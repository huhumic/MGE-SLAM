"""Atomic completed-frame checkpoints for local benchmark runners (trusted files)."""
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch

RUNTIME = ('params','variables','keyframe_list','keyframe_time_indices','gt_w2c_all_frames',
           'exp_list','exp','adaptive_budget_counts','tracking_early_stop_iters',
           'mapping_early_stop_iters','candidate_bank','descriptor_frontend_pose',
           'tracking_iter_time_sum','tracking_iter_time_count','mapping_iter_time_sum',
           'mapping_iter_time_count','tracking_frame_time_sum','tracking_frame_time_count',
           'mapping_frame_time_sum','mapping_frame_time_count')


def identity(config):
    ignored={'workdir','run_name','load_checkpoint','checkpoint_time_idx','save_checkpoints',
             'checkpoint_interval','resume_state','profile_stages','checkpoint_every'}
    c={k:v for k,v in config.items() if k not in ignored}
    data=config.get('data',{})
    manifest=Path(data.get('basedir',''))/data.get('sequence','')/'PREPARATION_MANIFEST.json'
    c['_manifest_hash']=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    return hashlib.sha256(json.dumps(c,sort_keys=True,default=str).encode()).hexdigest()


def rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(x):
    random.setstate(x['python']);np.random.set_state(x['numpy']);torch.set_rng_state(x['torch'].cpu())
    if x['cuda']:torch.cuda.set_rng_state_all([v.cpu() for v in x['cuda']])


def load(config, output_dir):
    marker=Path(output_dir)/'checkpoints/LATEST.json'
    explicit=config.get('resume_state')
    if explicit is False or (not explicit and not marker.exists()):return None
    path=Path(explicit) if explicit else Path(json.loads(marker.read_text())['path'])
    state=torch.load(path,weights_only=False)
    if state.get('version')!=1 or state['identity']!=identity(config):
        raise ValueError('Resume checkpoint configuration/input identity mismatch: '+str(path))
    (Path(output_dir)/'RESUME_CONTEXT.json').write_text(json.dumps({'checkpoint':str(path),'next_frame':state['next_frame'],'formal_efficiency_eligible':False}))
    print('[checkpoint] restored',path,'next frame',state['next_frame'],flush=True)
    return state


def save(config,output_dir,next_frame,total_frames,scope,extra=None):
    interval=int(config.get('checkpoint_every',200))
    if interval<=0 or (next_frame%interval and next_frame!=total_frames):return
    started=time.perf_counter();directory=Path(output_dir)/'checkpoints';directory.mkdir(parents=True,exist_ok=True)
    prior=sorted(directory.glob('frame_*.pt'))
    estimate=prior[-1].stat().st_size if prior else 0
    if shutil.disk_usage(directory).free < max(5*1024**3, estimate*2):
        with (directory/'OVERHEAD.jsonl').open('a') as f:
            f.write(json.dumps({'next_frame':next_frame,'status':'SKIPPED_DISK_RESERVE','retained_previous':True})+'\n')
        print('[checkpoint] low disk reserve; previous checkpoint retained',flush=True)
        return
    state={'version':1,'identity':identity(config),'next_frame':next_frame,
           'runtime':{k:scope[k] for k in RUNTIME if k in scope},'rng':rng(),'extra':extra() if extra else None,
           'optimizer_policy':'native optimizers recreated at each frame boundary'}
    if torch.cuda.is_available():torch.cuda.synchronize()
    target=directory/f'frame_{next_frame:06d}.pt';temporary=target.with_suffix('.pt.part')
    with temporary.open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(temporary,target)
    marker=directory/'LATEST.json';temp=directory/'LATEST.json.part'
    temp.write_text(json.dumps({'path':str(target),'next_frame':next_frame}));os.replace(temp,marker)
    for old in sorted(directory.glob('frame_*.pt'))[:-2]:old.unlink()
    with (directory/'OVERHEAD.jsonl').open('a') as f:f.write(json.dumps({'next_frame':next_frame,'seconds':time.perf_counter()-started,'bytes':target.stat().st_size})+'\n')
    print('[checkpoint] saved',target,flush=True)
