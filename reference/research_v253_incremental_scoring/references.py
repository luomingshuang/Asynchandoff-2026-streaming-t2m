from asynchandoff.paths import resolve_path as _release_path
"""Precompute unchanged scorer text/GT inputs on CPU, outside timed playback."""
from pathlib import Path
import os,json,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v253_incremental_scoring'
def main():
 import numpy as np,torch
 from humanml_pipeline.native_quality import NativeQuality
 from research_v249_dualend_validation.common import save
 os.nice(19);torch.set_num_threads(1);ev=NativeQuality();p=B/'research_v149_official_batch_framework/official_data/plan_00.json';plan=json.loads(p.read_text())['rows'];texts=[];gt=[];sources=[]
 for q in plan:
  src=_release_path('data','HumanML3D/new_joint_vecs')/(q['name']+'.npy');texts.append(ev.text(q['tokens']));gt.append(ev.motion(np.load(src)));sources.append(dict(path=str(src),SHA256=hashlib.sha256(src.read_bytes()).hexdigest()))
  if len(gt)%128==0:save(R/'reference_progress.json',dict(completed=len(gt),N=len(plan)))
 temp=R/'references.tmp'
 with temp.open('wb')as f:np.savez_compressed(f,texts=np.stack(texts),gt=np.stack(gt))
 temp.replace(R/'references.npz');save(R/'references.json',dict(N=len(plan),plan_SHA256=hashlib.sha256(p.read_bytes()).hexdigest(),SHA256=hashlib.sha256((R/'references.npz').read_bytes()).hexdigest(),sources=sources,unchanged_GT_scoring=True))
if __name__=='__main__':
 try:main()
 except BaseException:(R/'references_failure.json').write_text(json.dumps(dict(error=traceback.format_exc())));raise
