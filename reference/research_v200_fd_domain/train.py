from asynchandoff.paths import resolve_path as _release_path
from pathlib import Path
import os,json,time,hashlib,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path(str(_release_path('workspace', '')));R=B/'research_v200_fd_domain';C=B/'research_v158_source_residual/teacher_train_pairs';D=Path(str(_release_path('data', 'HumanML3D')))
def save(p,x):
 q=Path(p).with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def main():
 os.nice(15)
 import numpy as np,torch
 torch.set_num_threads(1);torch.manual_seed(192000)
 from research_v196_semantic_connector.model import Connector
 from research_v16_recovery.runtime_api_v16 import default_initial_history
 from research_v16_recovery.humanml_pipeline.boundary_solver import recover263,PARENTS
 ck=torch.load(B/'research_v158_source_residual/v4/best.pt',map_location='cpu',weights_only=True)['model']
 model=Connector(ck['mean'],ck['std']);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
 rec=json.loads((C/'manifest.json').read_text())['records'];test={n.lstrip('M')for n in (D/'test.txt').read_text().split()};assert all(x['name'].lstrip('M')not in test for x in rec)
 groups={sp:{x['name'].lstrip('M')for x in rec if x['split']==sp}for sp in ['train','val']};assert not groups['train']&groups['val']
 data={sp:{'entry':[],'exit':[]}for sp in ['train','val']}
 capture=json.loads((R/'capture_manifest.json').read_text())['records']
 assert len(capture)==864
 for row in capture:
  p=R/row['raw_path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['raw_SHA256'];z=np.load(p);sp=row['split'];assert row['name'].lstrip('M')not in test
  data[sp]['entry'].append((z['entry_history'].astype(np.float32),z['source'][:80].astype(np.float32)))
  data[sp]['exit'].append((z['exit_history'].astype(np.float32),z['exit_future'].astype(np.float32)))
 idle=np.asarray([f.native263 for f in default_initial_history()],np.float32)
 def batch(sp,rng,N=8):
  stratum=int(rng.integers(3));role='exit'if stratum==2 else'entry';xs=data[sp][role];pairs=[xs[int(rng.integers(len(xs)))]for _ in range(N)]
  histories=[idle if stratum==0 else x[0]for x in pairs]
  return torch.from_numpy(np.stack(histories)),torch.from_numpy(np.stack([x[1]for x in pairs]))
 def objective(h,s,k):
  mid,aux=model(h,s,k,True);base=aux['base'];j=recover263(torch.cat([h,mid,s[:,:3]],1));bj=recover263(torch.cat([h,base,s[:,:3]],1))
  def physical(j):
   acc=torch.linalg.vector_norm(torch.diff(j,n=2,dim=1)*400,dim=-1)[:,11:13+k];jerk=torch.linalg.vector_norm(torch.diff(j,n=3,dim=1)*8000,dim=-1)[:,10:13+k]
   aj=acc.mean(-1).amax(-1);ar=acc[...,0].amax(-1);jj=jerk.mean(-1).amax(-1)
   feet=j[:,12:14+k,[7,10,8,11]];speed=torch.linalg.vector_norm(torch.diff(feet,dim=1)[...,[0,2]],dim=-1)*20
   heights=.5*(feet[:,:-1,:,1]+feet[:,1:,:,1]);weight=torch.sigmoid((.05-heights)/.01).detach();slide=(speed.square()*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1)
   floor=torch.relu((-.008-j[:,13:13+k,:,1].amin((1,2)))/.01).square()
   return aj,ar,jj,slide,floor
  aj,ar,jj,slide,floor=physical(j)
  with torch.no_grad():baj,bar,bjj,bs,bf=physical(bj)
  # Fixed analytic contact reference: candidate foot lifting cannot remove loss terms.
  feet=j[:,12:14+k,[7,10,8,11]];basefeet=bj[:,12:14+k,[7,10,8,11]]
  reference_contact=((basefeet[:,:-1,:,1]<.05)&(basefeet[:,1:,:,1]<.05)).detach()
  speed=torch.linalg.vector_norm(torch.diff(feet,dim=1)[...,[0,2]],dim=-1)*20
  base_speed=torch.linalg.vector_norm(torch.diff(basefeet,dim=1)[...,[0,2]],dim=-1)*20
  count=reference_contact.sum((1,2)).clamp_min(1)
  slide=(speed.square()*reference_contact).sum((1,2))/count
  bs=(base_speed.square()*reference_contact).sum((1,2))/count
  contact_frames=(basefeet[:,:,1]<.05).detach()
  lift=(torch.relu((feet[:,:,1]-basefeet[:,:,1]-.005)/.01).square()*contact_frames).sum((1,2))/contact_frames.sum((1,2)).clamp_min(1)
  # Exact deployment bridge stencils, worst-case normalized safety barriers,
  # contact loss and explicit improvement relative to the matched analytic gap.
  barrier=torch.relu(aj/25-.8).square()+torch.relu(ar/25-.8).square()+torch.relu(jj/200-1).square()
  improve=torch.relu((jj-.90*bjj)/200)+.2*torch.relu((aj-.95*baj)/25)
  prior=aux['coeff'].square().mean()
  contact_regress=torch.relu((slide-bs)/.04).square()
  loss=(barrier+improve+.15*(jj/200).square()+2*slide+2*contact_regress+5*floor).mean()+.002*prior
  # Original analytic gates plus the cap400 budget, computed on training boundaries only.
  with torch.no_grad():
   feet=bj[:,13:13+k,[7,10,8,11]];low=(feet[:,:-1,:,1]<.05)&(feet[:,1:,:,1]<.05);speed=torch.linalg.vector_norm(torch.diff(feet,dim=1)[...,[0,2]],dim=-1)*20
   exact_slide=(speed*low).sum((1,2))/low.sum((1,2)).clamp_min(1)
   bones=torch.linalg.vector_norm(bj[:,:,1:]-bj[:,:,list(PARENTS[1:])],dim=-1);ref=bones[:,:13].mean(1,keepdim=True);bone_rms=((bones[:,13:13+k]-ref).square().mean((1,2))).sqrt()
   floor_ok=bj[:,13:13+k,:,1].amin((1,2))>=-.01
   step_l=torch.linalg.vector_norm(bj[:,13,0]-bj[:,12,0],dim=-1);step_r=torch.linalg.vector_norm(bj[:,13+k,0]-bj[:,12+k,0],dim=-1)
   safe=(baj<=25)&(bar<=25)&(bjj<=400)&(exact_slide<=.3)&(bone_rms<=.02)&floor_ok&(step_l<=.1)&(step_r<=.1)
  scale=mid.new_tensor([.015,.025,.025,.035]+[.045]*63)
  deviation=((mid[...,:67]-base[...,:67])/scale).square().mean((1,2))
  anchor=(deviation*safe).mean()
  nonregress=((torch.relu((jj-bjj)/200).square()+torch.relu((aj-baj)/25).square()+torch.relu((ar-bar)/25).square())*safe).mean()
  loss=loss+8*anchor+2*nonregress+2*lift.mean()
  return loss,dict(contact_lift=float(lift.mean().detach()),analytic_safe_fraction=float(safe.float().mean()),safe_anchor=float(anchor.detach()),safe_nonregress=float(nonregress.detach()),loss=float(loss.detach()),jerk=float(jj.mean().detach()),analytic_jerk=float(bjj.mean()),acc=float(aj.mean().detach()),slide=float(slide.mean().detach()),floor=float(floor.mean().detach()),coeff=float(aux['coeff'].abs().mean().detach()))
 # Identity at initialization, finite root/lower-body gradients, source path identity.
 h,s=batch('val',np.random.default_rng(192002));mid,a=model(h,s,8,True);identity=float((mid-a['base']).abs().max());assert identity<2e-5
 loss,terms=objective(h,s,8);loss.backward();grad=float(model.out.weight.grad.norm());assert grad>0 and torch.isfinite(model.out.weight.grad).all();opt.zero_grad(set_to_none=True)
 reg=dict(seed=192000,steps=800,batch=8,gaps=[4,6,8,12,16,24,32],parameters=sum(p.numel()for p in model.parameters()),CPU_only=True,train_teacher_clips=len(data['train']['entry']),val_teacher_clips=len(data['val']['entry']),FD_domain_boundary_roles=['entry','exit'],training_strata=['standing_entry','FD_entry','exit'],strata_sampling='equal, same K candidates and no role flag',train_boundary_pairs=sum(len(x)for x in data['train'].values()),val_boundary_pairs=sum(len(x)for x in data['val'].values()),training_data_capture_SHA256=hashlib.sha256((R/'capture_manifest.json').read_bytes()).hexdigest(),test_overlap=0,provider_training='joint all3, single shared checkpoint',train_deployment_matched_inserted_gap=True,source_edited=False,no_evaluator_reward=True,fixed_analytic_contact_reference=True,contact_lift_allowance_m=.005,analytic_feasibility_conditioned_anchor=True,anchor_weight=8,nonregression_weight=2,inference_candidates_per_K=1,inference_optimizer_steps=0,selection='lowest fixed validation physical objective only; official test not used',initial_identity_max=identity,output_gradient_norm=grad,FD_T2M_trainable=0,code_SHA256={n:hashlib.sha256(((B/'research_v196_semantic_connector/model.py')if n=='model.py'else R/n).read_bytes()).hexdigest()for n in ['model.py','train.py']},frozen_experiments_modified=False)
 (R/'registration.json').write_text(json.dumps(reg,indent=2));rng=np.random.default_rng(192000);best=float('inf');start=time.monotonic();history=[]
 for step in range(801):
  if step:
   model.train();h,s=batch('train',rng);k=int(rng.choice(reg['gaps']));opt.zero_grad(set_to_none=True);loss,term=objective(h,s,k);assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters());torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if step%100==0:
   model.eval();vr=np.random.default_rng(192001);rows=[]
   with torch.no_grad():
    for k in reg['gaps']:
     for _ in range(2):_,m=objective(*batch('val',vr),k);rows.append(m)
   avg={k:float(np.mean([x[k]for x in rows]))for k in rows[0]};history.append(dict(step=step,**avg))
   if avg['loss']<best:best=avg['loss'];torch.save(dict(model=model.state_dict(),step=step,validation=avg),R/'best.pt')
   save(R/'progress.json',dict(step=step,steps=800,validation=avg,best=best,wall_s=time.monotonic()-start));save(R/'validation_history.json',history);print(step,avg,flush=True)
 selected=torch.load(R/'best.pt',map_location='cpu',weights_only=True);save(R/'complete.json',dict(steps=800,selected_step=selected['step'],validation=selected['validation'],wall_s=time.monotonic()-start,checkpoint_SHA256=hashlib.sha256((R/'best.pt').read_bytes()).hexdigest(),test_used_for_selection=False))
if __name__=='__main__':
 try:main()
 except BaseException:save(R/'failure.json',dict(error=traceback.format_exc()));raise
