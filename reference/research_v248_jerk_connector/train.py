from asynchandoff.paths import resolve_path as _release_path
"""Train/validation-only source preservation on the actual fixed prefix scope.

Same frozen official text/motion encoders are used as training losses: disclose
this dependence; held-out metrics are not independent perceptual evidence.
Neither test captions nor test motion arrays participate in optimization/selection.
"""
from pathlib import Path
import os,json,time,hashlib,traceback
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));BASE=B/'research_v248_jerk_connector';MODE='semantic';VARIANT=os.environ['VARIANT'];R=BASE/VARIANT;DEVICE='cuda';CAP=B/'research_v200_fd_domain';D=Path(str(_release_path('data', 'HumanML3D')))
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 import numpy as np,torch
 from .model import Connector
 from research_v196_semantic_connector.model import Connector as Prior
 from research_v16_recovery.runtime_api_v16 import default_initial_history
 from research_v16_recovery.humanml_pipeline.boundary_solver import recover263,PARENTS
 from humanml_pipeline.native_quality import NativeQuality
 os.nice(15);torch.set_num_threads(1);torch.backends.cudnn.enabled=False;torch.manual_seed(216000);R.mkdir(exist_ok=True)
 initial=torch.load(B/'research_v216_semantic_connector/semantic_no_attention/best.pt',map_location='cpu',weights_only=True)['model'];model=Connector(initial['mean'],initial['std']);missing,unexpected=model.load_state_dict(initial,strict=False);assert not unexpected and missing==['smooth_mix']
 reference=Prior(initial['mean'],initial['std']);reference.load_state_dict(initial);reference.eval().requires_grad_(False)
 rows=json.loads((CAP/'capture_manifest.json').read_text())['records'];test={n.lstrip('M')for n in(D/'test.txt').read_text().split()};data={s:[]for s in ['train','val']};quality=NativeQuality();ev=quality.ev;ev.eval().requires_grad_(False);text_cache={}
 for row in rows:
  assert row['name'].lstrip('M')not in test;path=CAP/row['raw_path'];assert sha(path)==row['raw_SHA256'];z=np.load(path);tokens=tuple(row['source_record']['tokens'])
  if tokens not in text_cache:text_cache[tokens]=torch.from_numpy(quality.text(tokens))
  data[row['split']].append(dict(family=row['name'].lstrip('M'),provider=row['provider'],source=z['source'].astype(np.float32),h=z['entry_history'].astype(np.float32),eh=z['exit_history'].astype(np.float32),es=z['exit_future'].astype(np.float32),text=text_cache[tokens]))
 assert not({x['family']for x in data['train']}&{x['family']for x in data['val']})
 model.to(DEVICE);reference.to(DEVICE);ev.t2m_moveencoder.to(DEVICE);ev.t2m_motionencoder.to(DEVICE);ev.metric_mean=torch.as_tensor(ev.metric_mean,device=DEVICE);ev.metric_std=torch.as_tensor(ev.metric_std,device=DEVICE)
 def embed(x):
  x=x.to(DEVICE);y=(x-ev.metric_mean)/ev.metric_std;y=ev.t2m_moveencoder(y[...,:-4]);lengths=torch.full((len(x),),x.shape[1]//4,dtype=torch.long)
  return ev.t2m_motionencoder(y,lengths).flatten(1)
 bank_records=[]
 for provider in ['salad','motionhiflow','motiongpt3']:bank_records.extend([x for x in data['train']if x['provider']==provider][:24])
 with torch.no_grad():bank=embed(torch.from_numpy(np.stack([x['source'][:80]for x in bank_records])))
 bank_families=[x['family']for x in bank_records];idle=np.asarray([f.native263 for f in default_initial_history()],np.float32)
 def batch(split,rng,role=None):
  records=data[split];picked=[];families=set()
  while len(picked)<8:
   row=records[int(rng.integers(len(records)))]
   if row['family']in families:continue
   picked.append(row);families.add(row['family'])
  role=int(rng.integers(5))if role is None else role
  n=int(rng.choice([40,64,80,96]));crop=n-int(rng.integers(4));gaps=[4,6,8,12,16,24,32];k=int(rng.choice(gaps,p=[.2,.2,.2,.15,.1,.075,.075]))
  if role==4:h=np.stack([x['eh']for x in picked]);s=np.stack([x['es']for x in picked]);crop=16
  else:h=np.stack([idle if role<2 else x['h']for x in picked]);s=np.stack([x['source'][:n]for x in picked])
  eligible=[i for i,f in enumerate(bank_families)if f not in families];neg=bank[torch.from_numpy(rng.choice(eligible,24,replace=False))]
  return torch.from_numpy(h).to(DEVICE),torch.from_numpy(s).to(DEVICE),torch.stack([x['text']for x in picked]).to(DEVICE),k,crop,role,neg
 def objective(h,s,text,k,crop,role,neg,compute_semantic):
  mid,aux=model(h,s,k,True);base=aux['base'];full=torch.cat([mid,s],1);assert torch.equal(full[:,k:],s)
  j=recover263(torch.cat([h,mid,s[:,:3]],1));bj=recover263(torch.cat([h,base,s[:,:3]],1))
  acc=torch.linalg.vector_norm(torch.diff(j,n=2,dim=1)*400,dim=-1)[:,11:13+k];jerk=torch.linalg.vector_norm(torch.diff(j,n=3,dim=1)*8000,dim=-1)[:,10:13+k]
  aj=acc.mean(-1).amax(-1);ar=acc[...,0].amax(-1);jj=jerk.mean(-1).amax(-1)
  feet=j[:,12:14+k,[7,10,8,11]];bfeet=bj[:,12:14+k,[7,10,8,11]];contact=((bfeet[:,:-1,:,1]<.05)&(bfeet[:,1:,:,1]<.05)).detach();count=contact.sum((1,2)).clamp_min(1)
  v=torch.linalg.vector_norm(torch.diff(feet,dim=1)[...,[0,2]],dim=-1)*20;bv=torch.linalg.vector_norm(torch.diff(bfeet,dim=1)[...,[0,2]],dim=-1)*20;slide=(v*contact).sum((1,2))/count;bs=(bv*contact).sum((1,2))/count
  floor=torch.relu((-.008-j[:,13:13+k,:,1].amin((1,2)))/.01).square()
  bones=torch.linalg.vector_norm(j[:,:,1:]-j[:,:,list(PARENTS[1:])],dim=-1);bone_rms=((bones[:,13:13+k]-bones[:,:13].mean(1,keepdim=True)).square().mean((1,2))).sqrt()
  # Match actual gate budgets. Do not reward inert motion below feasible budgets.
  physical=(3*torch.relu(aj/25-.8).square()+3*torch.relu(ar/25-.8).square()+3*torch.relu(jj/800-.8).square()+3*floor+2*torch.relu(bone_rms/.02-.8).square()+torch.relu(slide/.3-.8).square()+.5*torch.relu((slide-bs-.02)/.1).square()).mean()+.002*aux['coeff'].square().mean()
  with torch.no_grad():
   refmid=reference(h,s,k);rj=recover263(torch.cat([h,refmid,s[:,:3]],1));racc=torch.linalg.vector_norm(torch.diff(rj,n=2,dim=1)*400,dim=-1)[:,11:13+k];rjerk=torch.linalg.vector_norm(torch.diff(rj,n=3,dim=1)*8000,dim=-1)[:,10:13+k];rjj=rjerk.mean(-1).amax(-1)
   rf=rj[:,12:14+k,[7,10,8,11]];refmask=((rf[:,:-1,:,1]<.05)&(rf[:,1:,:,1]<.05))|contact;refcount=refmask.sum((1,2)).clamp_min(1);refv=torch.linalg.vector_norm(torch.diff(rf,dim=1)[...,[0,2]],dim=-1)*20;refslide=(refv*refmask).sum((1,2))/refcount
  fixedslide=(v*refmask).sum((1,2))/refcount
  lift=(torch.relu((feet[:,:,1]-rf[:,:,1]-.005)/.01).square()*(rf[:,:,1]<.05)).mean()
  # Persistent cost below the old hinge plateau, plus C49 non-regression.
  jerk_cost=.10*(jj/200).square().mean()+.10*(jerk.mean((1,2))/100).square().mean()+2*torch.relu((jj-rjj)/200).square().mean()
  contact_cost=2*torch.relu((fixedslide-refslide)/.05).square().mean()+.5*fixedslide.mean()+2*lift
  physical=physical+jerk_cost+contact_cost
  semantic_guard=mid.new_zeros(());refcos=mid.new_zeros(())
  semantic=mid.new_zeros(());cosine=semantic;ranking=semantic;margin=semantic;moment=semantic;whole=semantic
  if compute_semantic and role!=4:
   with torch.no_grad():teacher=embed(s[:,:crop]);teacher_full=embed(s)
   pred=embed(full[:,:crop]);pred_full=embed(full)
   cosine=(1-torch.nn.functional.cosine_similarity(pred,teacher,dim=-1)).mean();whole=(1-torch.nn.functional.cosine_similarity(pred_full,teacher_full,dim=-1)).mean()
   dt=torch.cdist(text,torch.cat([teacher,neg],0));dp=torch.cdist(text,torch.cat([pred,neg],0));ranking=torch.nn.functional.kl_div((-dp/.5).log_softmax(-1),(-dt/.5).softmax(-1),reduction='batchmean')
   no_self=dt.detach().clone();ix=torch.arange(len(s));no_self[ix,ix]=float('inf');rivals=no_self.topk(3,largest=False).indices
   target_margin=dt.diag()[:,None]-dt.gather(1,rivals);student_margin=dp.diag()[:,None]-dp.gather(1,rivals);margin=torch.relu(student_margin-target_margin).mean()
   moment=(pred.mean(0)-teacher.mean(0)).square().mean()+.2*(pred.std(0,unbiased=False)-teacher.std(0,unbiased=False)).square().mean()+.1*(torch.cdist(pred,pred)-torch.cdist(teacher,teacher)).square().mean()
   with torch.no_grad():refemb=embed(torch.cat([refmid,s],1)[:,:crop]);refcos=(1-torch.nn.functional.cosine_similarity(refemb,teacher,dim=-1)).mean();refmatch=torch.linalg.vector_norm(refemb-text,dim=-1)
   semantic_guard=10*torch.relu((1-torch.nn.functional.cosine_similarity(pred,teacher,dim=-1))-(1-torch.nn.functional.cosine_similarity(refemb,teacher,dim=-1))-.002).mean()+2*torch.relu(torch.linalg.vector_norm(pred-text,dim=-1)-refmatch-.01).mean()
   semantic=5*cosine+2*ranking+2*margin+.5*moment+whole+semantic_guard
  loss=physical+(semantic if MODE=='semantic'else 0)
  terms=dict(selection_loss=float((physical+semantic).detach()),physical=float(physical.detach()),semantic=float(semantic.detach()),cosine=float(cosine.detach()),ranking=float(ranking.detach()),top3_margin=float(margin.detach()),moment=float(moment.detach()),whole_sequence_cosine=float(whole.detach()),jerk=float(jj.mean().detach()),acc=float(aj.mean().detach()),slide=float(slide.mean().detach()),bone_RMS=float(bone_rms.mean().detach()),floor=float(floor.mean().detach()))
  terms.update(ref_jerk=float(rjj.mean()),fixed_slide=float(fixedslide.mean().detach()),ref_fixed_slide=float(refslide.mean()),ref_cosine=float(refcos),semantic_guard=float(semantic_guard.detach()),contact_lift=float(lift.detach()))
  return loss,terms
 # Validation uses the unchanged deployed CPU seam gate, not only a loss proxy.
 from research_v16_recovery.humanml_pipeline.native_fd import NativeHumanMLFD
 from research_v154_boundary_overlap.overlap_v3 import gate
 from utils.motion_process import recover_joint_positions_263
 actor=NativeHumanMLFD.__new__(NativeHumanMLFD);actor.np=np;actor.recover=recover_joint_positions_263
 def gate_rate(h,s,k,mid):
  values=[]
  for hh,ss,mm in zip(h.detach().cpu().numpy(),s.detach().cpu().numpy(),mid.detach().cpu().numpy()):
   hist=tuple(actor._frames(hh));frames=tuple(actor._frames(np.concatenate([hh,mm,ss]),hist,'validation_gap'))
   assert np.array_equal(np.asarray([f.native263 for f in frames[13+k:]],np.float32),ss)
   values.append(gate(hist,frames[13:13+k],frames[13+k:])['passed'])
  return float(np.mean(values))
 # Warm-start equivalence, frozen encoder and source bypass are checked explicitly.
 probe=batch('val',np.random.default_rng(216001),role=0);h,s,text,k,crop,role,neg=probe
 with torch.no_grad():err=float((model(h,s,k)-reference(h,s,k)).abs().max())
 assert err<2e-5;loss,terms=objective(*probe,True);loss.backward();gradient=float(model.out.weight.grad.norm());assert gradient>0 and all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters());assert all(p.grad is None for p in ev.parameters())
 model.zero_grad(set_to_none=True);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);steps=1200
 save(R/'registration.json',dict(loss_mode=MODE,steps=steps,batch=8,parameters=sum(p.numel()for p in model.parameters()),same_checkpoint_all_providers=True,source_edited=False,source_bypass_byte_exact=True,rotations_fixed_to_analytic=True,architecture='same 189188-param network; variant controls quartic versus sextic residual envelope',warmstart='frozen C49',warmstart_error=err,gradient_norm=gradient,train_clips=len(data['train']),val_clips=len(data['val']),test_family_overlap=0,metric_encoders_frozen=True,same_official_evaluation_encoder_used_in_training=True,no_test_caption_or_motion_training=True,FD_T2M_trainable_parameters=0,semantic_scope='actual firstGT-length bridge+source prefix plus whole emitted sequence consistency',selection='same fixed validation physical+semantic criterion for both loss ablations',train_manifest_SHA256=sha(CAP/'capture_manifest.json'),code_SHA256={'model.py':sha(BASE/'model.py'),'train_no_attention.py':sha(BASE/'train.py')},full_test_not_authorized_by_this_script=True,variant=VARIANT,metric_RNN_backend='native CUDA; cuDNN disabled; encoder remains frozen eval',training_objective_shared_between_variants=True,semantic_encoder_dependence_disclosed=True,test_results_used_for_development_not_untouched_confirmation=True))
 rng=np.random.default_rng(216000);best=float('inf');hist=[];start=time.monotonic()
 for step in range(steps+1):
  if step:
   model.train();model.smooth_mix.fill_(0 if VARIANT=='loss_only'else min(1,max(0,(step-200)/400)));inputs=batch('train',rng);opt.zero_grad(set_to_none=True);loss,_=objective(*inputs,MODE=='semantic');assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters());torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
  if step%200==0:
   model.eval();vr=np.random.default_rng(216002);vals=[]
   with torch.no_grad():
    for r in [0,2,4]:
     for kk in [4,6,8,12,16,24,32]:
      inp=list(batch('val',vr,role=r));inp[3]=kk;_,m=objective(*inp,True);m['role']=r;m['gate_pass']=gate_rate(inp[0],inp[1],kk,model(inp[0],inp[1],kk));m['ref_gate_pass']=gate_rate(inp[0],inp[1],kk,reference(inp[0],inp[1],kk));vals.append(m)
   avg={key:float(np.mean([x[key]for x in vals]))for key in vals[0]};hist.append(dict(step=step,**avg))
   eligible=all(np.mean([v['jerk']for v in vals if v['role']==r])<=.98*np.mean([v['ref_jerk']for v in vals if v['role']==r]) and np.mean([v['fixed_slide']for v in vals if v['role']==r])<=np.mean([v['ref_fixed_slide']for v in vals if v['role']==r])+.001 for r in [0,2,4]) and all(np.mean([v['cosine']for v in vals if v['role']==r])<=np.mean([v['ref_cosine']for v in vals if v['role']==r])+.002 for r in [0,2])
   eligible=eligible and (VARIANT=='loss_only' or float(model.smooth_mix)>=1-1e-8) and all(np.mean([v['gate_pass']for v in vals if v['role']==r])>=np.mean([v['ref_gate_pass']for v in vals if v['role']==r]) for r in [0,2,4])
   avg['eligible']=bool(eligible);avg['smooth_mix']=float(model.smooth_mix)
   if eligible and avg['selection_loss']<best:best=avg['selection_loss'];torch.save(dict(model=model.state_dict(),step=step,validation=avg),R/'best.pt')
   torch.save(dict(model=model.state_dict(),step=step,validation=avg),R/'last.pt')
   save(R/'progress.json',dict(step=step,steps=steps,validation=avg,best=best if np.isfinite(best) else None,wall_s=time.monotonic()-start));save(R/'validation_history.json',hist);print(step,avg,flush=True)
 save(R/'complete.json',dict(steps=steps,qualified=(R/'best.pt').exists(),wall_s=time.monotonic()-start,checkpoint_SHA256=sha(R/'best.pt')if(R/'best.pt').exists()else None,test_used_for_selection=False,no_automatic_promotion=True))
if __name__=='__main__':
 try:main()
 except BaseException:save(R/'failure.json',dict(error=traceback.format_exc()));raise
