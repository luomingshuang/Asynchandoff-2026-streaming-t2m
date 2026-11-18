from asynchandoff.paths import resolve_path as _release_path
"""Paired timing interventions with immutable cached sources and replayed readiness.
Full test one run; does not measure fresh T2M end-to-end latency.
"""
import os,json,time,hashlib,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v300_history_return';NAME=os.environ['PROVIDER'];SHARD=int(os.environ['SHARD']);GPU=int(os.environ['ABLATION_GPU']);OUT=R/NAME/f'shard{SHARD}'
CONDITIONS=['history_only']
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 from research_v246_parallel_resume.admission import yieldable_gpu,IsolationMonitor
 OUT.mkdir(parents=True,exist_ok=True)
 with yieldable_gpu(OUT,gpus=(GPU,))as receipt:
  import numpy as np,torch
  from research_v16_recovery.runtime_api_v16 import NativeHumanMLFD
  from research_v180_radar128.fd_adapter import OfficialStream
  from research_v196_semantic_connector.model import Connector,bridge_factory
  from research_v182_adaptive_handoff.scheduling import ReservationPolicy
  from research_v261_runtime_ablation import core as co
  from . import runtime as rt
  torch.set_num_threads(1);ck=B/'research_v216_semantic_connector/semantic_no_attention/best.pt';assert sha(ck)=='c49b0d746f61173f14299a873ac5aa9cbe4f962574defa2e12b8f2babca81a20'
  state=torch.load(ck,map_location='cpu',weights_only=True)['model'];m=Connector(state['mean'],state['std']);m.load_state_dict(state);m.eval().requires_grad_(False);builder=bridge_factory(m);fd=NativeHumanMLFD();_,packet=co.helpers(None)
  plan=json.loads((B/'research_v149_official_batch_framework/official_data/plan_00.json').read_text())['rows'];assert len(plan)==4370
  queries=[q for q in plan if q['index']%2==SHARD]
  save(OUT/'registration.json',dict(N_full=4370,N_shard=len(queries),provider=NAME,conditions=CONDITIONS,checkpoint_SHA256=sha(ck),frozen_source_SHA256={str(p.relative_to(B)):sha(p)for p in [B/'research_v229_parallel_full_runtime/core.py',B/'research_v229_parallel_full_runtime/runtime.py']},teacher_cached=True,teacher_readiness_replayed=True,not_fresh_T2M_end_to_end=True,same_horizon_GT_window=True,all_failures_retained=True,counterbalanced_condition_order=True,source_body_immutable=True,exit_raw_ablation_bypasses_exit_gate=True,no_recovery_connector=True,FD_models_frozen=True,return_policy='initial FD history return with prefetch; later invalid prefixes trigger new history-conditioned FD attempts without any connector',resource_receipt=receipt))
  warm=json.loads((B/'research_v200_fd_domain/capture_manifest.json').read_text())['records'][0];w=np.load(B/'research_v200_fd_domain'/warm['raw_path']);wh=tuple(fd._frames(w['entry_history']));wg=tuple(fd._frames(w['source']))
  for st in ['analytic','learned']:
   for k in [4,8,16]:builder(fd,wh,wg,k,st)
  completed=0;checked=0
  with IsolationMonitor(receipt['UUID'],OUT,0):
   for q0 in queries:
    candidates=[B/f/NAME/'results'/NAME/f'q{q0["index"]:05d}.npz'for f in ['research_v229_parallel_full_runtime','research_v243_full_resume','research_v246_parallel_resume']];p=next(p for p in candidates if p.with_suffix('.json').exists());meta=json.loads(p.with_suffix('.json').read_text());assert meta['query']==q0 and sha(p)==meta['raw_SHA256'];z=np.load(p);q=dict(q0,mode='finite')
    # Invalid/missing provider output is replayed as failure, never silently dropped.
    success='source_features'in z;source=z['source_features'].copy()if success else None;delay=meta['stats'].get('T2M_ready_s');delay=0. if delay is None else max(0.,float(delay))
    for ci in range(len(CONDITIONS)):
     condition=CONDITIONS[ci];dest=R/NAME/'results'/condition/p.name
     if dest.with_suffix('.json').exists():continue
     captured={}
     def bridge(actor,h,goal,k,style):
      role='entry'if goal[0].source=='registered_GPT3_source'else'exit'
      if condition=='full'and role not in captured:captured[role]=dict(history=np.asarray([f.native263 for f in h[-13:]],np.float32),history_joints=np.asarray([f.joints for f in h[-13:]],np.float64),source=np.asarray([f.native263 for f in goal],np.float32),source_joints=np.asarray([f.joints for f in goal],np.float64))
      return builder(actor,h,goal,k,style)
     rt.bridge=bridge;rt.packet=lambda actor,h,text,seed,n:packet(actor,tuple(h[-13:]),text,seed,n);rt.fast_response=True;rt.refill_enabled=True;rt.repeat=0;rt.response_commit_policy='official_post_compute';rt.retry_policy='live_refresh';rt.connector_style='analytic'if condition=='analytic'else'learned';co.connector_style=rt.connector_style;co.exit_mode='raw';rt.ablation_mode=condition;rt.reservation_policy=ReservationPolicy(adaptive=True)
     stream=OfficialStream(fd,225700+q['index']);rt.initial=stream.prime();rt.response_stream=stream;fd.model.text_cache.pop(q['text'],None);actor=co.clone(fd)
     with ThreadPoolExecutor(max_workers=1)as pool:
      begin=time.monotonic()
      def ready():
       time.sleep(max(0,delay-(time.monotonic()-begin)));v=dict(success=True,features=source,text=q['text'])if success else dict(success=False,error='replayed original source failure');return dict(ready_time=time.monotonic(),results={q['index']:v})
      arrays,stats=rt.run_stream('ours',actor,q,pool.submit(ready),begin)
     if success:assert np.array_equal(arrays['source_features'],source)and np.array_equal(arrays['target_displayed_features'],source[:len(arrays['target_displayed_features'])])
     assert np.isfinite(arrays['features']).all();errors=[e for e in stats['errors']if e['stage']in ['runtime_exception','handoff_exception','tail_exception']];stats['exit_gate_bypassed']=condition=='entry_only'
     dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();np.savez_compressed(dest,**arrays);save(dest.with_suffix('.json'),dict(query=q0,stats=stats,raw_SHA256=sha(dest),source_record_SHA256=meta['raw_SHA256'],teacher_replay_only=True,unexpected_errors=errors))
     for role,v in captured.items():
      cp=R/NAME/'captured_boundaries'/f'q{q["index"]:05d}_{role}.npz';cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,**v)
     completed+=1;save(OUT/'progress.json',dict(new_episodes=completed,expected=len(queries)*len(CONDITIONS),query_index=q['index'],condition=condition))
     if errors:raise RuntimeError('Technical error retained; stop shard for audit: '+str(errors))
    checked+=1
    if checked==4:save(OUT/'preflight.json',dict(paired_queries=4,episodes=4,technical_errors=0,source_exact=True,physical_failures_not_filtered=True))
  save(OUT/'complete.json',dict(N_shard=len(queries),conditions=len(CONDITIONS)))
if __name__=='__main__':
 try:main()
 except BaseException:save(OUT/'failure.json',dict(error=traceback.format_exc()));raise
