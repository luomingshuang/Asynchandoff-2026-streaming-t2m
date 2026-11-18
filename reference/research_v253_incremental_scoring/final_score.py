from asynchandoff.paths import resolve_path as _release_path
"""Full actual-playback merged scoring; provenance and host latency kept separate."""
from pathlib import Path
import os,json,time,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v246_parallel_resume'
O=B/'research_v253_incremental_scoring'
def save(n,x):
 p=O/n;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 while not(R/'complete.json').exists():
  if(R/'failure.json').exists():raise RuntimeError('Worker failure retained; no incomplete summary')
  time.sleep(15)
 import numpy as np,torch
 from humanml_pipeline.native_quality import NativeQuality
 from research_v159_gpt3_full.observation import observed_features
 torch.set_num_threads(1);os.nice(15);ev=NativeQuality();plan=json.loads((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_text())['rows'];texts=[];gt=[]
 rp=O/'references.npz';rm=O/'references.json'
 if rp.exists() and rm.exists():
  metadata=json.loads(rm.read_text());assert metadata['N']==len(plan) and hashlib.sha256(rp.read_bytes()).hexdigest()==metadata['SHA256'] and hashlib.sha256((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_bytes()).hexdigest()==metadata['plan_SHA256'];references=np.load(rp);texts=list(references['texts']);gt=list(references['gt'])
 else:
  for q in plan:texts.append(ev.text(q['tokens']));gt.append(ev.motion(np.load(_release_path('data','HumanML3D/new_joint_vecs')/(q['name']+'.npy'))))
 def avg(v):
  a=[float(x)for x in v if x is not None and np.isfinite(float(x))];return dict(N=len(a),mean=float(np.mean(a))if a else None,P95=float(np.percentile(a,95))if a else None)
 results={};checked=set()
 for name in ['fd_official','salad','motiongpt3','motionhiflow']:
  emb=[];stats=[];phys=[];hosts=[]
  folders=['research_v246_parallel_resume']if name=='fd_official'else['research_v229_parallel_full_runtime','research_v243_full_resume','research_v246_parallel_resume']
  for q in plan:
   for folder in folders:
    root=B/folder/name;p=root/'results'/name/f'q{q["index"]:05d}.npz'
    if p.with_suffix('.json').exists():break
   else:raise RuntimeError('Missing actual playback record')
   if str(root)not in checked:
    for mp in [root/'isolation'/name/'isolation_monitor.json',root/'services'/name/'isolation_monitor.json']:
     if mp.exists():assert not json.loads(mp.read_text())['any_competing_compute'],str(mp)
    checked.add(str(root))
   m=json.loads(p.with_suffix('.json').read_text());assert m['query']==q and hashlib.sha256(p.read_bytes()).hexdigest()==m['raw_SHA256'];z=np.load(p);j=z['joints'];x,_=observed_features(z['features'][:q['feature_length']],j[:q['feature_length']]);cache=O/name/f'q{q["index"]:05d}.npz';cm=cache.with_suffix('.json');valid=cache.exists() and cm.exists() and json.loads(cm.read_text())['source_SHA256']==m['raw_SHA256'];emb.append(np.load(cache)['embedding'] if valid else ev.motion(x));stats.append(m['stats']);hosts.append(folder)
   feet=j[:,[7,10,8,11]];low=(feet[:-1,:,1]<.05)&(feet[1:,:,1]<.05);speed=np.linalg.norm(np.diff(feet,axis=0)[...,[0,2]],axis=-1)*20;jerk=np.linalg.norm(np.diff(j,n=3,axis=0)*8000,axis=-1);phys.append(dict(jerk_P95=float(np.percentile(jerk,95)),slide=float(speed[low].mean())if low.any()else None,penetration=float((feet[:,:,1]<-.01).mean())))
   if len(emb)%128==0:save('score_progress.json',dict(condition=name,completed=len(emb),N=4370))
  metric=ev.ev;metric.reset();metric.text_embeddings=[torch.from_numpy(v)[None]for v in texts];metric.gtmotion_embeddings=[torch.from_numpy(v)[None]for v in gt];metric.recmotion_embeddings=[torch.from_numpy(v)[None]for v in emb];torch.manual_seed(1234);np.random.seed(1234)
  with torch.no_grad():quality={k:float(v.item())for k,v in metric.compute(sanity_flag=False).items()}
  latkeys=['first_FD_response_wall_s','first_target_wall_s','full_target_wall_s','unserved_s','scheduler_lateness_P95_s']
  results[name]=dict(N=4370,quality=quality,full_target=sum(s['full_target_displayed']for s in stats)if name!='fd_official'else None,zero_target=sum(bool(s['zero_target_frames'])for s in stats)if name!='fd_official'else None,latency={k:avg(s.get(k)for s in stats)for k in latkeys},latency_by_cohort={h:{k:avg(s.get(k)for s,cohort in zip(stats,hosts)if cohort==h)for k in latkeys}for h in set(hosts)},host_sample_counts={h:hosts.count(h)for h in set(hosts)},physical={k:avg(v[k]for v in phys)for k in ['jerk_P95','slide','penetration']},no_cross_host_latency_superiority_claim=True,not_human_naturalness=True)
  save('scores/'+name+'.json',results[name])
 save('scores/summary.json',dict(conditions=results,N=4370,repeats=1,all_failures_and_holds_retained=True,actual_playback_GT_prefix=True,latency_requires_cohort_comparison=True,no_automatic_paper_update=True))
if __name__=='__main__':
 try:main()
 except BaseException:save('score_failure.json',dict(error=traceback.format_exc()));raise
