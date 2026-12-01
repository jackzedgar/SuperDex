"""Bounded hardware/implementation probe; fixture weights never enter formal A1."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from a1_data_sources import ROOT,RUN,write
from a1_world_model import A1WorldModel
from a1_geometry import A1Geometry

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['W0','W1','matched'],required=True);p.add_argument('--run',required=True);a=p.parse_args()
    assert os.environ['A1_REMOTE_JOB_NAME']==a.run
    torch.set_num_threads(2);torch.manual_seed(301106);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from torch._inductor import config as compiler
    compiler.compile_threads=1
    out=RUN/a.run;out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    fixture=RUN/'hardware_fixture_20261030_001';meta=json.loads((fixture/'manifest.json').read_text())
    assert not meta['formal'] and meta['tasks']==40 and len(meta['object_keys'])==19 and meta['windows']==480
    assert hashlib.sha256((fixture/'fixture.npz').read_bytes()).hexdigest()==meta['fixture_sha256']
    with np.load(fixture/'fixture.npz') as f:data={k:torch.from_numpy(f[k].copy()).cuda() for k in f.files}
    assert set(data['object_id'].cpu().tolist())==set(range(19))
    geometry=None
    if a.kind!='W0':
        kin=[dict(np.load(ROOT/f'data/a1_processed/assets/hands/{s}/kinematics.npz')) for s in ['right','left']]
        grids=[dict(np.load(ROOT/f'data/a1_geometry/objects/{key}/sdf.npz')) for key in meta['object_keys']]
        geometry=A1Geometry(kin,grids).cuda()
    def make(kind):
        m=A1WorldModel(kind,geometry if kind=='W1' else None,23).cuda()
        for key in ['input_mean','input_std','delta_std','loss_std']:getattr(m,key).copy_(data[key])
        return m
    write(out/'registration.json',dict(formal=False,purpose='Hardware sizing and full architecture implementation checks only',kind=a.kind,fixture_sha256=meta['fixture_sha256'],tasks=40,objects=19,hidden=[2048]*3,training_horizon=8,evaluation_horizons=[8,32],updates=2 if a.kind!='matched' else 0,microbatches=40,microbatch_size=512,distinct_formal_training_windows=False,weights_reused=False,fixed_test_opened=False,precision='float32,noTF32,noAMP',compile_threads=1))
    if a.kind=='matched':
        w0,w1=make('W0'),make('W1');l0=[v for v in w0.net if isinstance(v,torch.nn.Linear)];l1=[v for v in w1.net if isinstance(v,torch.nn.Linear)]
        assert all(torch.equal(x.bias,y.bias) for x,y in zip(l0,l1))
        assert torch.equal(l0[0].weight,l1[0].weight[:,:l0[0].in_features]) and torch.count_nonzero(l1[0].weight[:,l0[0].in_features:])==0
        assert all(torch.equal(x.weight,y.weight) for x,y in zip(l0[1:],l1[1:]))
        selected=torch.tensor([int(torch.nonzero(data['object_id']==i)[0,0]) for i in range(19)],device='cuda')
        s=data['start'][selected].detach().requires_grad_(True);mask=data['mask'][selected];ids=data['object_id'][selected]
        feat=geometry.features(s,mask,ids);grad=torch.autograd.grad(feat.square().sum(),s)[0]
        assert torch.isfinite(feat).all() and torch.isfinite(grad).all()
        absent=feat.reshape(19,2,21,4)*(1-mask[:,:,None,None]);assert torch.count_nonzero(absent)==0
        maxima={}
        with torch.no_grad():
            for horizon in [8,32]:
                maximum=0.
                for start in range(0,480,64):
                    b={k:data[k][start:start+64] for k in ['start','commands','target','mask','context','object_id']}
                    x=w0.rollout(b['start'],b['commands'][:,:horizon],b['mask'],b['context'],b['object_id']);y=w1.rollout(b['start'],b['commands'][:,:horizon],b['mask'],b['context'],b['object_id'])
                    assert torch.isfinite(x).all() and torch.isfinite(y).all();maximum=max(maximum,float((x-y).abs().max()))
                assert maximum<=1e-6;maxima[str(horizon)]=maximum
        write(out/'summary.json',dict(status='complete',formal=False,matched_rollout_max_absolute_difference=maxima,all19_SDF_feature_and_input_gradients_finite=True,absent_hand_features_zero=True,seconds=time.monotonic()-started,weights_saved=False,formal_A1_complete=False))
        return
    model=make(a.kind);opt=torch.optim.Adam(model.net.parameters(),lr=2e-4)
    model.forward=torch.compile(model.forward,fullgraph=True,dynamic=False)
    timings=[]
    for update in range(1,3):
        torch.cuda.synchronize();before=time.monotonic();opt.zero_grad(set_to_none=True);loss_sum=0.;micro_times=[]
        rng=np.random.default_rng(301106+update)
        for micro in range(40):
            ids=torch.from_numpy(rng.integers(0,480,size=512)).cuda();b={k:data[k][ids] for k in ['start','commands','target','mask','context','object_id']}
            pred=model.rollout(b['start'],b['commands'][:,:8],b['mask'],b['context'],b['object_id']);loss=model.dynamics_loss(pred,b['target'][:,:8],b['mask'])
            assert torch.isfinite(loss);(loss/40).backward();loss_sum+=float(loss.detach())/40
            write(out/'progress.json',dict(update=update,microbatch=micro+1,seconds=time.monotonic()-started,torch_peak_bytes=torch.cuda.max_memory_allocated()))
        norm=torch.nn.utils.clip_grad_norm_(model.net.parameters(),1.);assert torch.isfinite(norm);opt.step();torch.cuda.synchronize()
        row=dict(update=update,seconds=time.monotonic()-before,loss=loss_sum,preclip_gradient_norm=float(norm),torch_peak_bytes=torch.cuda.max_memory_allocated());timings.append(row)
        with (out/'timings.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    write(out/'summary.json',dict(status='complete',formal=False,kind=a.kind,model_configuration=model.config(),updates=2,microbatches=40,microbatch_size=512,training_horizon=8,fixture_only_repeated_windows=True,seconds=time.monotonic()-started,timings=timings,steady_optimizer_only_2000_updates_GPUh=timings[-1]['seconds']*2000/3600,excludes_real_dataset_IO_and_validation=True,co_tenancy_may_change=True,weights_saved=False,formal_A1_complete=False))

if __name__=='__main__':main()
