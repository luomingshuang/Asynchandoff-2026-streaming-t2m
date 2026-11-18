from asynchandoff.paths import resolve_path as _release_path
"""Independent CPU embedding cache; immutable playback inputs, no GPU work."""
from pathlib import Path
import os,json,time,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v253_incremental_scoring'
def main():
 import numpy as np,torch
 from humanml_pipeline.native_quality import NativeQuality
 from research_v159_gpt3_full.observation import observed_features
 from research_v249_dualend_validation.common import save
 os.nice(19);torch.set_num_threads(1);ev=NativeQuality();plan=json.loads((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_text())['rows']
 names=['salad','motiongpt3','motionhiflow','fd_official'];done={n:set()for n in names}
 for n in names:
  (R/n).mkdir(parents=True,exist_ok=True)
  for p in (R/n).glob('q*.json'):
   if p.with_suffix('.npz').exists():done[n].add(int(p.stem[1:]))
 while True:
  changed=False
  for n in names:
   folders=['research_v246_parallel_resume']if n=='fd_official'else ['research_v229_parallel_full_runtime','research_v243_full_resume','research_v246_parallel_resume']
   batch=0
   for q in plan:
    i=q['index']
    if i in done[n]:continue
    source=None
    for folder in folders:
     p=B/folder/n/'results'/n/f'q{i:05d}.npz'
     if p.with_suffix('.json').exists():source=p;break
    if source is None:continue
    meta=json.loads(source.with_suffix('.json').read_text());digest=hashlib.sha256(source.read_bytes()).hexdigest();assert meta['query']==q and digest==meta['raw_SHA256']
    with np.load(source)as z:
     features,_=observed_features(z['features'][:q['feature_length']],z['joints'][:q['feature_length']]);emb=ev.motion(features)
    dest=R/n/f'q{i:05d}.npz';temp=dest.with_suffix('.tmp')
    with temp.open('wb')as f:np.savez_compressed(f,embedding=emb)
    temp.replace(dest);save(dest.with_suffix('.json'),dict(index=i,source=str(source),source_SHA256=digest,scope='actual played GT-length prefix',not_final_quality=True));done[n].add(i);batch+=1;changed=True
    if batch==32:break
   save(R/'progress.json',dict(completed={n:len(v)for n,v in done.items()},N=len(plan),GPU_used=False,source_modified=False,no_partial_paper_metrics=True))
  if all(len(v)==len(plan)for v in done.values()):save(R/'complete.json',dict(N=len(plan),conditions=names));return
  if not changed:time.sleep(30)
if __name__=='__main__':
 try:main()
 except BaseException:
  R.mkdir(exist_ok=True,parents=True);(R/'failure.json').write_text(json.dumps(dict(error=traceback.format_exc())));raise
