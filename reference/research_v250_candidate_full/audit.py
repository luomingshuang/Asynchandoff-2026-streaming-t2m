from asynchandoff.paths import resolve_path as _release_path
"""Full cached-source entry ablation. Not exit/realtime or unseen-provider evidence."""
from pathlib import Path
import os,json,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));NAME=os.environ['PROVIDER'];R=B/'research_v250_candidate_full'/NAME
GAPS=[4,6,8,12,16,24,32]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):
 p=R/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 import sys,numpy as np,torch
 from humanml_pipeline.native_quality import NativeQuality
 from research_v214_table2_local_boundaries.score_utils import equal_table2
 from research_v214_table2_local_boundaries.common import load
 from research_v196_semantic_connector.model import bridge_factory
 from research_v248_jerk_connector.model import Connector
 from research_v16_recovery.humanml_pipeline.native_fd import NativeHumanMLFD
 from research_v16_recovery.runtime_api_v16 import default_initial_history
 from research_v16_recovery.humanml_pipeline.contracts import Frame
 sys.path.insert(0,str(_release_path('fd')))
 from utils.motion_process import recover_joint_positions_263
 torch.set_num_threads(1);os.nice(15);R.mkdir(parents=True,exist_ok=True)
 checkpoint=B/'research_v248_jerk_connector/loss_only/best.pt';digest=sha(checkpoint);assert digest=='f68267f6740fb3bdf987fb215f05b592777d535cce93af1bffe9f74bed90648b'
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model'];model=Connector(state['mean'],state['std']);model.load_state_dict(state);model.eval().requires_grad_(False);bridge=bridge_factory(model);actor=NativeHumanMLFD.__new__(NativeHumanMLFD);actor.np=np;actor.recover=recover_joint_positions_263;history=tuple(default_initial_history());ev=NativeQuality();plan=json.loads((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_text())['rows'];assert len(plan)==4370
 save('registration.json',dict(N=4370,provider=NAME,checkpoint_SHA256=digest,history='identical default_initial_history train initialization',candidate_gaps=GAPS,selection='first physical pass; no semantic reranking',budget_identical=True,fallback='same official FD sample',body_immutable=True,window='unchanged first GT-length native263 prefix',matched_K8_includes_rejected_candidates=True,CPU_only=True,not_exit_or_realtime_evidence=True,shared_evaluator_training_disclosed=True,not_a_replacement_for_frozen_Table2=True,candidate='validated loss_only step1000',reference='R244 C49 and analytic; exact same raw source metrics asserted'))
 embeddings={k:[]for k in ['raw_source','learned']};texts=[];gts=[];cases=[]
 for i,q in enumerate(plan):
  if NAME=='salad':
   p=B/'research_v224_salad50_full/source'/f'q{q["index"]:05d}.npz';z=np.load(p);src=np.load(B/'research_v224_salad50_full/outputs'/p.name)['source_features'];sj=z['source_joints']
  else:z,_=load(NAME,q);src=z['source_features'];sj=z['source_joints']
  original=hashlib.sha256(src.tobytes()).hexdigest();goal=tuple(Frame(j,x,'immutable_T2M')for x,j in zip(src,sj));row=dict(index=q['index'],source_SHA256=original,styles={})
  embeddings['raw_source'].append(ev.motion(equal_table2(src,q['feature_length'])))
  for style in ['learned']:
   cache={};attempts=[];selected=None
   b8,t8,a8=bridge(actor,history,goal,8,style);cache[8]=(b8,t8,a8)
   ab,at,aa=bridge(actor,history,goal,8,'analytic')
   af=np.asarray([f.joints for f in history[-1:]+ab+at[:1]],float)[:,[7,10,8,11]];lf=np.asarray([f.joints for f in history[-1:]+b8+t8[:1]],float)[:,[7,10,8,11]];ref=(af[:-1,:,1]<.05)&(af[1:,:,1]<.05);own=(lf[:-1,:,1]<.05)&(lf[1:,:,1]<.05);speed=np.linalg.norm(np.diff(lf,axis=0)[...,[0,2]],axis=-1)*20
   a8['fixed_contact']=dict(reference_pairs=int(ref.sum()),mean=float(speed[ref].mean())if ref.any()else None,speed_sum=float(speed[ref].sum()),lost_reference_contacts=int((ref&~own).sum()))
   for k in GAPS:
    b,t,a=cache[k]if k in cache else bridge(actor,history,goal,k,style);attempts.append(dict(K=k,audit=a))
    if a['passed']:selected=(b,t,k,a);break
   if selected:
    b,t,k,a=selected;target=np.asarray([f.native263 for f in t],np.float32);assert np.array_equal(target,src);features=np.asarray([f.native263 for f in b+t],np.float32)
   else:
    k=None;fp=B/'research_v149_official_batch_framework/official_batch_quality/fd_official/r00'/f'q{q["index"]:05d}.npz';fm=json.loads(fp.with_suffix('.json').read_text());assert fm['query']==q and sha(fp)==fm['raw_SHA256'];features=np.load(fp)['features']
   embeddings[style].append(ev.motion(equal_table2(features,q['feature_length'])));row['styles'][style]=dict(entered=selected is not None,K=k,attempts=attempts,matched_K8=a8)
  assert hashlib.sha256(src.tobytes()).hexdigest()==original;cases.append(row);texts.append(ev.text(q['tokens']));gts.append(ev.motion(np.load(_release_path('data','HumanML3D/new_joint_vecs')/(q['name']+'.npy'))))
  if(i+1)%32==0:save('progress.json',dict(completed=i+1,N=4370,provider=NAME))
 metrics={}
 for name,values in embeddings.items():
  m=ev.ev;m.reset();m.text_embeddings=[torch.from_numpy(v)[None]for v in texts];m.gtmotion_embeddings=[torch.from_numpy(v)[None]for v in gts];m.recmotion_embeddings=[torch.from_numpy(v)[None]for v in values];torch.manual_seed(1234);np.random.seed(1234)
  with torch.no_grad():metrics[name]={k:float(v.item())for k,v in m.compute(sanity_flag=False).items()}
 reference=json.loads((B/'research_v244_matched_entry_full'/NAME/'summary.json').read_text())
 for key in ['R_precision_top_1','R_precision_top_2','R_precision_top_3','FID','Matching_score']:assert abs(metrics['raw_source'][key]-reference['metrics']['raw_source'][key])<1e-5,('Raw source protocol drift',key)
 contact=[c['styles']['learned']['matched_K8']['fixed_contact']for c in cases];defined=[c['mean']for c in contact if c['mean']is not None];pairs=sum(c['reference_pairs']for c in contact);expected=json.loads((B/'research_v247_fixed_contact'/NAME/'summary.json').read_text())['stats']['analytic']['valid_reference_pairs'];assert pairs==expected
 save('fixed_contact_summary.json',dict(N=4370,N_queries_defined=len(defined),reference_pairs=pairs,per_query_mean=sum(defined)/len(defined),pair_weighted_mean=sum(c['speed_sum']for c in contact)/pairs,lost_reference_contacts=sum(c['lost_reference_contacts']for c in contact)))
 save('cases.json',cases);save('summary.json' ,dict(N=4370,metrics=metrics,admitted={s:sum(c['styles'][s]['entered']for c in cases)for s in ['learned']},not_realtime=True,all_failures_retained=True));save('complete.json',dict(N=4370))
if __name__=='__main__':
 try:main()
 except BaseException:R.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=traceback.format_exc()));raise
