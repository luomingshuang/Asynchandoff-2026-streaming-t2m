from asynchandoff.paths import resolve_path as _release_path
"""Wait for candidate full quality; compare with frozen FD under the same q/evaluator/window."""
from pathlib import Path
import os,json,time,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='')
B=Path(str(_release_path('workspace', '')));R=B/'research_v251_fd_comparison';C=B/'research_v250_candidate_full'
def save(n,x):
 p=R/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def main():
 while not all((C/n/'complete.json').exists()for n in ['salad','motiongpt3','motionhiflow']):
  for n in ['salad','motiongpt3','motionhiflow']:
   if(C/n/'failure.json').exists():raise RuntimeError('Candidate full evaluation failed: '+n)
  time.sleep(15)
 ref=B/'research_v219_table2_full/motiongpt3/summary.json';f=json.loads(ref.read_text());assert f['N']==4370;fd=f['metrics']['FD_native'];rows=[dict(method='FD native batch reference',N=4370,metrics=fd)]
 for name in ['salad','motiongpt3','motionhiflow']:
  old=json.loads((B/'research_v244_matched_entry_full'/name/'summary.json').read_text());new=json.loads((C/name/'summary.json').read_text());assert new['N']==old['N']==4370
  for label,m in [('C49',old['metrics']['learned']),('new_loss',new['metrics']['learned'])]:rows.append(dict(method=label,provider=name,N=4370,metrics=m,delta_vs_FD={k:m[k]-fd[k]for k in ['R_precision_top_1','R_precision_top_2','R_precision_top_3','FID','Matching_score','Diversity']}))
 save('full_quality.json',dict(rows=rows,FD_reference_file=str(ref),FD_reference_SHA256=hashlib.sha256(ref.read_bytes()).hexdigest(),scope='fixed-history entry native263 GT-length prefix, common plan/evaluator/seed and official FD fallback; not real-clock playback',repeats=1,no_published_FD_numbers_substituted=True,no_automatic_paper_update=True))
if __name__=='__main__':
 try:main()
 except BaseException:save('full_quality_failure.json',dict(error=traceback.format_exc()));raise
