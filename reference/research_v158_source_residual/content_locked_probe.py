from asynchandoff.paths import resolve_path as _release_path
"""Lock every native T2M frame. Transitions occupy editable FD-side slots only."""
from pathlib import Path
import os,json,time,traceback,hashlib
B=Path(str(_release_path('workspace', '')));A=B/'research_v158_source_residual/content_locked';R=B/'research_v149_official_batch_framework'
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False));q.replace(p)
def main():
 A.mkdir(parents=True,exist_ok=True)
 from research_v40_extended_comparison.admission import yieldable_gpu,IsolationMonitor
 with yieldable_gpu(A,gpus=(4,7))as receipt:
  save(A/'admission.json',receipt)
  import torch,numpy as np,copy,threading
  torch.set_num_threads(1)
  from .model_v4 import Model
  from research_v16_recovery.runtime_api_v16 import NativeHumanMLFD,default_initial_history
  from research_v16_recovery.humanml_pipeline.contracts import Frame
  from research_v16_recovery.humanml_pipeline.motion_integrity import recover_native_numpy,verify_target_content
  from research_v16_recovery.humanml_pipeline.native_boundary_basis import decode_kinematic_gap,interior_envelope
  from research_v154_boundary_overlap.overlap_v3 import gate
  from research_v79_prefix_pruning.pruning import prefix_necessary_audit
  from humanml_pipeline.native_quality import NativeQuality
  from research_v143_teacher_framework.display import recode_actual
  ck=torch.load(B/'research_v158_source_residual/v4/best.pt',map_location='cpu',weights_only=True);head=Model(ck['model']['mean'],ck['model']['std']);head.load_state_dict(ck['model']);head.eval().requires_grad_(False);fd=NativeHumanMLFD();quality=NativeQuality();ev=quality.ev;ev.diversity_times=40
  plan=json.loads((R/'official_data/plan_00.json').read_text())['rows'];ids=list(range(320,384));text=[];reference=[];emb={};rows=[]
  save(A/'registration.json',dict(indices=ids,N=64,checkpoint_step=ck['step'],target_native_lock=True,no_T2M_frame_removed=True,entry_gaps=[8,12,16,24,32],max_pending_response=32,exit_replaces_FD_first16_only=True,actual_prefix_and_actual_target_reported_separately=True,not_online_clocked=True,FD_configuration=fd.runtime_configuration))
  def frames(x,j):return tuple(Frame(tuple(map(tuple,b)),tuple(a),'content_locked')for a,b in zip(x,j))
  def equal(x,L):
   x=x[:L]
   return np.concatenate([x,np.repeat(x[-1:],L-len(x),axis=0)])if len(x)<L else x
  def recode(x,j):return recode_actual(x,j,np.arange(len(x)))[0]
  def packet(actor,h,txt,seed,n):
   f=[]
   while len(f)<n:
    a=tuple(actor.react(h+tuple(f),txt,seed))
    if not a:raise RuntimeError('Empty FD response')
    f.extend(a)
   return tuple(f[:n])
  def bridge(actor,h,goal,gap,style):
   hf=np.asarray([v.native263 for v in h[-13:]],np.float32);sf=np.asarray([v.native263 for v in goal],np.float32);ht=torch.tensor(hf)[None];st=torch.tensor(sf)[None]
   with torch.inference_mode():
    base=decode_kinematic_gap(ht,st,None,gap_frames=gap,hard_boundary=True,use_stance_velocity=True)
    if style=='learned':
     norm=lambda x:((x-head.mean)/head.std).clamp(-10,10)
     context=torch.cat([norm(ht[:,-1]),norm(st).mean(1),norm(st[:,0])],-1);alpha=torch.sigmoid(head.net(context));groups=torch.cat([alpha[:,:1].expand(-1,3),alpha[:,1:2],alpha[:,2:3].expand(-1,63),alpha[:,3:4].expand(-1,126)],-1)[:,None]
     protect=base.new_ones(193);protect[:4]=0
     for joint in [0,1,3,4,6,7,9,10]:protect[4+3*joint:4+3*(joint+1)]=0
     env=interior_envelope(gap,hard_boundary=True,device=base.device,dtype=base.dtype);source_pose=st[:,:1,:193].expand(-1,gap,-1);prefix=base[:,:,:193]+env*groups*protect[None,None]*(source_pose-base[:,:,:193]);proposed=torch.cat([prefix,base[:,:,193:]],-1)
     from .model import complete_velocity
     base=complete_velocity(proposed,base)
   mid=base[0].numpy();f=tuple(actor._frames(np.concatenate([hf,mid,sf]),h[-13:],'locked_'+style));b=f[13:13+gap];tail=f[13+gap:];audit=gate(h[-13:],b,tail);content=verify_target_content(goal,tail);assert content['passed'];audit['source_lock']=content
   return b,tail,audit
  with IsolationMonitor(receipt['UUID'],A,0):
   for i in ids:
    query=plan[i];G=query['feature_length'];ref=np.load(Path(str(_release_path('data', 'HumanML3D/new_joint_vecs')))/(query['name']+'.npy'))
    with torch.inference_mode():text.append(quality.text(query['tokens']));reference.append(quality.motion(ref))
    z=np.load(R/'official_batch_quality/fd_official/r00'/f'q{i:05d}.npz');fx=equal(z['features'],G)
    with torch.inference_mode():
     emb.setdefault('fd_official_native',[]).append(quality.motion(fx));emb.setdefault('fd_official_recoded',[]).append(quality.motion(recode(fx,recover_native_numpy(fx))))
    for backend in ['salad','motionhiflow','motiongpt3']:
     z=np.load(R/'official_batch_quality'/backend/'r00'/f'q{i:05d}.npz');source=z['source_features'];sj=z['source_joints'];goal=frames(source,sj);initial=tuple(default_initial_history());h=initial;response=();entry_bridge=();target=();outlet=();attempts=[];entered=False;exit_passed=False
     actor=copy.copy(fd);actor.vae=copy.deepcopy(fd.vae);actor.vae.clear_cache();actor.lock=threading.RLock();actor.session=None
     for retry in range(5):
      for gap in [8,12,16,24,32]:
       for style in ['learned','analytic']:
        b,t,a=bridge(actor,h,goal,gap,style);attempts.append(dict(response_frames=len(response),gap=gap,style=style,entry=a))
        if a['passed']:entered=True;entry_bridge=b;target=t;break
       if entered:break
      if entered or retry==4:break
      p=packet(actor,h,query['text'],159320+i,8);a=prefix_necessary_audit(h,p);attempts[-1]['FD_response_audit']=a
      if not a['passed']:break
      h+=p;response+=p
     fd_response_frames=len(response)
     if entered:
      h+=entry_bridge;response+=entry_bridge;assert len(target)==len(goal)
      assert np.array_equal(np.asarray([v.native263 for v in target]),source)
      fresh=packet(actor,h+target,query['text'],160320+i,32);exit_audits=[]
      for style in ['learned','analytic']:
       b,t,a=bridge(actor,h+target,fresh[16:],16,style);exit_audits.append(dict(style=style,audit=a))
       if a['passed']:outlet=b+t;exit_passed=True;break
     else:
      static=np.asarray(h[-1].native263,np.float32).copy();static[:3]=0;static[193:259]=0;target=tuple(Frame(h[-1].joints,tuple(static),'pending_static')for _ in range(len(goal)));exit_audits=[]
     emitted=response+target+outlet;ex=np.asarray([v.native263 for v in emitted]);ej=np.asarray([v.joints for v in emitted]);tx=np.asarray([v.native263 for v in target]);tj=np.asarray([v.joints for v in target])
     if response and not entered:ex[len(response)-1,:3]=0;ex[len(response)-1,193:259]=0
     raw=A/backend/f'q{i:05d}.npz';raw.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(raw,features=ex,joints=ej,target_features=tx,target_joints=tj,source_features=source,source_joints=sj)
     variants={'original_native':equal(source,G),'source_recoded':equal(recode(source,sj),G),'actual_target_native':equal(tx,G),'actual_target_recoded':equal(recode(tx,tj),G),'actual_prefix_native':equal(ex,G),'actual_prefix_recoded':equal(recode(ex,ej),G)}
     with torch.inference_mode():
      for name,v in variants.items():emb.setdefault(backend+':'+name,[]).append(quality.motion(v))
     rows.append(dict(backend=backend,index=i,entered=entered,source_native_frames=len(source),played_target_frames=len(source)if entered else 0,target_native_byte_exact=bool(entered and np.array_equal(tx,source)),source_frame_indices=list(range(len(response),len(response)+len(source)))if entered else [],FD_response_frames=fd_response_frames,entry_bridge_frames=len(entry_bridge),exit_bridge_passed=exit_passed,entry_attempts=attempts,exit_attempts=exit_audits,raw_path=str(raw.relative_to(A)),raw_SHA256=hashlib.sha256(raw.read_bytes()).hexdigest(),not_online_clocked=True));save(A/'audit.json',rows)
     del actor
    save(A/'progress.json',dict(completed=len(text),N=64,last_index=i))
  metrics={}
  for name,m in emb.items():
   ev.reset();ev.text_embeddings=[torch.as_tensor(a)[None]for a in text];ev.gtmotion_embeddings=[torch.as_tensor(a)[None]for a in reference];ev.recmotion_embeddings=[torch.as_tensor(a)[None]for a in m];torch.manual_seed(159320);np.random.seed(159320)
   with torch.inference_mode():metrics[name]={k:float(v.item())for k,v in ev.compute(sanity_flag=False).items()}
  save(A/'summary.json',dict(N=64,metrics=metrics,entry_counts={k:sum(r['entered']for r in rows if r['backend']==k)for k in ['salad','motionhiflow','motiongpt3']},exit_counts={k:sum(r['exit_bridge_passed']for r in rows if r['backend']==k)for k in ['salad','motionhiflow','motiongpt3']},all_native_target_frames_preserved=True,target_window_not_end_to_end_score=True,small_sample_only=True,not_online_clocked=True))
if __name__=='__main__':
 try:main()
 except BaseException:save(A/'failure.json',dict(error=traceback.format_exc()));raise
