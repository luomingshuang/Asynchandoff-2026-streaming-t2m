from asynchandoff.paths import resolve_path as _release_path
"""Full captured VALIDATION boundaries; no test results or promotion decision."""
from pathlib import Path
import os,json,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v248_jerk_connector'
def main():
 import torch,numpy as np,sys
 from research_v249_dualend_validation.common import heads,save
 from research_v196_semantic_connector.model import bridge_factory
 from research_v248_jerk_connector.model import Connector
 from research_v16_recovery.runtime_api_v16 import default_initial_history
 from research_v16_recovery.humanml_pipeline.native_fd import NativeHumanMLFD
 from research_v16_recovery.humanml_pipeline.contracts import Frame
 sys.path.insert(0,str(_release_path('fd')))
 from utils.motion_process import recover_joint_positions_263
 torch.set_num_threads(1);os.nice(15);variants,excluded=heads();p=R/'c2_window/last.pt'
 if p.exists():
  ck=torch.load(p,map_location='cpu',weights_only=True);s=ck['model'];m=Connector(s['mean'],s['std']);m.load_state_dict(s);m.eval().requires_grad_(False);variants.append(dict(name='c2_last_UNQUALIFIED_VALIDATION_ONLY',style='learned',model=m))
 actor=NativeHumanMLFD.__new__(NativeHumanMLFD);actor.np=np;actor.recover=recover_joint_positions_263;idle=tuple(default_initial_history());records=[r for r in json.loads((B/'research_v200_fd_domain/capture_manifest.json').read_text())['records']if r['split']=='val'];rows=[]
 for number,record in enumerate(records):
  z=np.load(B/'research_v200_fd_domain'/record['raw_path'])
  for role in ['standing_entry','FD_entry','exit']:
   hf=np.asarray([f.native263 for f in idle],np.float32)if role=='standing_entry'else z['entry_history']if role=='FD_entry'else z['exit_history'];sf=z['source']if role!='exit'else z['exit_future'];h=tuple(actor._frames(hf));goal=tuple(actor._frames(sf));ks=[4,6,8,12,16,24,32]if role!='exit'else[16,24,32];row=dict(provider=record['provider'],family=record['name'],role=role,heads={})
   for head in variants:
    bridge=bridge_factory(head['model']);attempts=[]
    for k in ks:
     _,_,a=bridge(actor,h,goal,k,head['style']);attempts.append(dict(K=k,audit=a))
    good=next((a for a in attempts if a['audit']['passed']),None);row['heads'][head['name']]=dict(first_pass_K=good['K']if good else None,attempts=attempts)
   rows.append(row)
  if(number+1)%8==0:save(R/'matched_validation_progress.json',dict(completed_records=number+1,N_records=len(records)))
 summary={}
 for head in variants:
  name=head['name'];summary[name]={}
  for role in ['standing_entry','FD_entry','exit']:
   rr=[r for r in rows if r['role']==role];common=[r for r in rr if r['heads']['C49']['first_pass_K']is not None and r['heads'][name]['first_pass_K']is not None];key=16 if role=='exit' else 8
   audits=[next(a['audit']for a in r['heads'][name]['attempts']if a['K']==key)for r in rr]
   summary[name][role]=dict(N=len(rr),admitted=sum(r['heads'][name]['first_pass_K']is not None for r in rr),common_admitted=len(common),mean_K_common=float(np.mean([r['heads'][name]['first_pass_K']for r in common]))if common else None,C49_mean_K_common=float(np.mean([r['heads']['C49']['first_pass_K']for r in common]))if common else None,matched_K=key,matched_jerk=float(np.mean([a['metrics']['jerk']for a in audits])),gate_failures={k:sum(not a['checks'][k]for a in audits)for k in audits[0]['checks']})
 save(R/'matched_validation.json',dict(summary=summary,cases=rows,excluded=excluded,validation_set_used_for_selection=True,not_test_performance=True,unqualified_checkpoint_diagnostic_only=True,no_automatic_promotion=True))
if __name__=='__main__':
 try:main()
 except BaseException:(R/'matched_validation_failure.json').write_text(json.dumps(dict(error=traceback.format_exc())));raise
