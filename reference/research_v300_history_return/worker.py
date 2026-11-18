from asynchandoff.paths import resolve_path as _release_path
"""Independent GPU embedding cache; frozen samples and scoring protocol are read-only."""
import os,json,time,hashlib,traceback,sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v300_history_return';SRC=R/'motiongpt3';CONDS=['history_only']
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_case(item):
 import numpy as np
 from research_v159_gpt3_full.observation import observed_features
 c,q=item;p=SRC/'results'/c/f'q{q["index"]:05d}.npz';m=json.loads(p.with_suffix('.json').read_text());assert m['query']==q and not m['unexpected_errors'];assert sha(p)==m['raw_SHA256']
 with np.load(p)as z:
  x,_=observed_features(z['features'][:q['feature_length']],z['joints'][:q['feature_length']]);j=z['joints'];feet=j[:,[7,10,8,11]];mask=(feet[:-1,:,1]<.05)&(feet[1:,:,1]<.05);speed=np.linalg.norm(np.diff(feet,axis=0)[...,[0,2]],axis=-1)*20
  phys=dict(jerk=float(np.percentile(np.linalg.norm(np.diff(j,n=3,axis=0)*8000,axis=-1),95)),slide=float(speed[mask].mean())if mask.any()else None,penetration=float((feet[:,:,1]<-.01).mean()))
 return c,q,x,dict(raw_SHA256=m['raw_SHA256'],stats=m['stats'],physical=phys)
def main():
 import numpy as np,torch
 from humanml_pipeline.native_quality import NativeQuality
 from research_v246_parallel_resume.admission import yieldable_gpu
 torch.set_num_threads(1)
 plan=json.loads((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_text())['rows'];assert len(plan)==4370
 pending=[]
 for c in CONDS:
  for q in plan:
   m=SRC/'results'/c/f'q{q["index"]:05d}.json';d=R/'cache'/c/m.name
   if m.exists()and not d.exists():pending.append((c,q))
 save(R/'scan.json',dict(available_unscored=len(pending),time=time.time()))
 if pending:
  with yieldable_gpu(R,gpus=(0,1,2,3,6,7))as receipt:
   save(R/'gpu_admission.json',receipt);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
   ev=NativeQuality();gpu=ev.ev.to('cuda').eval();count=0;parity_done=False
   with ThreadPoolExecutor(max_workers=4)as pool:
    for start in range(0,len(pending),128):
     rows=list(pool.map(load_case,pending[start:start+128]));groups=defaultdict(list)
     for row in rows:groups[len(row[2])].append(row)
     for length,items in groups.items():
      for a in range(0,len(items),32):
       batch=items[a:a+32];x=np.stack([z[2]for z in batch]).astype(np.float32)
       with torch.inference_mode():emb=gpu.get_motion_embeddings(torch.from_numpy(x).cuda(),[length]*len(batch)).cpu().numpy()
       if not parity_done and len(batch)>=2:
        gpu.cpu();cpu=[]
        with torch.inference_mode():
         for z in x[:8]:cpu.append(gpu.get_motion_embeddings(torch.from_numpy(z)[None],[length])[0].numpy())
        gpu.cuda();cpu=np.stack(cpu);error=float(np.max(np.abs(cpu-emb[:len(cpu)])));rel=float(np.linalg.norm(cpu-emb[:len(cpu)])/max(np.linalg.norm(cpu),1e-12));assert error<2e-4 and rel<2e-5,(error,rel)
        save(R/'gpu_cpu_parity.json',dict(N=len(cpu),max_abs_error=error,relative_l2_error=rel,atol=2e-4,rtol_l2=2e-5,exact_length_batches=True,TF32=False));parity_done=True
       for row,e in zip(batch,emb):
        c,q,_,meta=row;d=R/'cache'/c/f'q{q["index"]:05d}.npz';d.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(d,embedding=e);meta['embedding_SHA256']=sha(d);save(d.with_suffix('.json'),meta);count+=1
       if count%32==0:save(R/'progress.json',dict(new_cached=count,pending_at_start=len(pending),time=time.time()))
   save(R/'pass_complete.json',dict(new_cached=count,pending_at_start=len(pending),time=time.time()))
 # Official CPU metric aggregation is cheap relative to neural embedding extraction.
 if all((SRC/f'shard{s}/complete.json').exists()for s in [0,1])and all((R/'cache'/c/f'q{q["index"]:05d}.json').exists()for c in CONDS for q in plan):
  for s in [0,1]:assert json.loads((SRC/f'shard{s}/isolation_monitor.json').read_text())['any_competing_compute'] is False
  ev=NativeQuality();ref=B/'research_v253_incremental_scoring';assert sha(ref/'references.npz')==json.loads((ref/'references.json').read_text())['SHA256'];refs=np.load(ref/'references.npz');out={}
  def avg(v):
   v=[float(x)for x in v if x is not None and np.isfinite(float(x))];return dict(N=len(v),mean=float(np.mean(v))if v else None)
  for c in CONDS:
   es=[];stats=[];phys=[]
   for q in plan:
    d=R/'cache'/c/f'q{q["index"]:05d}.npz';m=json.loads(d.with_suffix('.json').read_text());assert sha(d)==m['embedding_SHA256'];raw=SRC/'results'/c/d.name;assert sha(raw)==m['raw_SHA256'];es.append(np.load(d)['embedding']);stats.append(m['stats']);phys.append(m['physical'])
   metric=ev.ev;metric.reset();metric.text_embeddings=[torch.from_numpy(v)[None]for v in refs['texts']];metric.gtmotion_embeddings=[torch.from_numpy(v)[None]for v in refs['gt']];metric.recmotion_embeddings=[torch.from_numpy(v)[None]for v in es];torch.manual_seed(1234);np.random.seed(1234)
   with torch.no_grad():quality={k:float(v.item())for k,v in metric.compute(sanity_flag=False).items()}
   out[c]=dict(N=4370,quality=quality,complete=sum(s['full_target_displayed']for s in stats),zero=sum(s['zero_target_frames']for s in stats),latency={k:avg(s.get(k)for s in stats)for k in ['first_FD_response_wall_s','first_target_wall_s','full_target_wall_s','unserved_s']},physical={k:avg(p[k]for p in phys)for k in ['jerk','slide','penetration']},teacher_replay_only=True,not_human_naturalness=True)
   save(R/'scores'/f'{c}.json',out[c])
  save(R/'scores/summary.json',dict(provider='motiongpt3',conditions=out,paired_plan=True,repeats=1,GPU_embedding_cache=True,frozen_inputs_unchanged=True))
if __name__=='__main__':
 try:main()
 except BaseException:save(R/'failure.json',dict(error=traceback.format_exc(),time=time.time()));raise
