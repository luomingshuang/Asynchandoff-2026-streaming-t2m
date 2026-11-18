"""Causal generated-motion alignment and task-specific observable completion.
No evaluator embeddings, GT motion, playback edits, or claim of general semantics.
"""
import numpy as np

def descriptor(frames):
 j=np.asarray([f.joints for f in frames],dtype=np.float64);p=j-j[:,0:1];side=j[:,2]-j[:,1];side[:,1]=0
 side/=np.maximum(np.linalg.norm(side,axis=1,keepdims=True),1e-8);front=np.cross(side,[0.,1.,0.])
 return np.stack([(p*side[:,None]).sum(-1),p[:,:,1],(p*front[:,None]).sum(-1)],-1).reshape(len(j),-1)

def align_prefix(committed,goal):
 """Endpoint of causal, monotone prefix DTW. Diagnostic trust gate is fixed.
 Full observed command prefix only; target future is generated, never GT.
 Both clocks may progress at rates between 1/4 and 4. No unconstrained endpoint jump.
 """
 if len(committed)<8:return dict(start_frame=0,accepted=True,reason='early_target_no_progress_yet')
 a=descriptor(committed);b=descriptor(goal.frames);n,m=len(a),len(b)
 cost=((a[:,None]-b[None])**2).mean(-1)
 # Local velocity guards against identical poses in opposite action phases.
 av=np.gradient(a,axis=0)*20;bv=np.gradient(b,axis=0)*20
 cost+=.01*((av[:,None]-bv[None])**2).mean(-1)
 D=np.full((n+1,m+1),np.inf);N=np.zeros_like(D);D[0,0]=0
 for i in range(1,n+1):
  for k in range(max(1,(i-1)//4),min(m,4*i)+1):
   prev=[(D[i-1,k-1],i-1,k-1),(D[i-1,k],i-1,k),(D[i,k-1],i,k-1)];_,u,v=min(prev)
   D[i,k]=D[u,v]+cost[i-1,k-1];N[i,k]=N[u,v]+1
 scores=D[n,1:]/np.maximum(N[n,1:],1);k=int(np.argmin(scores));rms=float(np.sqrt(scores[k]));accepted=np.isfinite(rms) and rms<=.18
 # Never consume final goal frame solely by matching; completion is independently observed.
 start=min(k,max(0,m-5)) if accepted else 0
 return dict(start_frame=int(start),accepted=bool(accepted),prefix_frames=n,pose_velocity_cost_rms=rms,reason='causal_prefix_DTW' if accepted else 'incompatible_generated_target',not_semantic_truth=True)

class ExecutionMonitor:
 def __init__(self,kind):
  if kind not in {'raise_lower','stop'}:raise ValueError('explicit registered task kind required')
  self.kind=kind;self.phase='settling' if kind=='stop' else 'await_raise';self.up=0;self.down=0;self.stable=0;self.events=[];self.frames=[]
 def observe(self,frame):
  self.frames.append(frame);j=np.asarray(frame.joints);signal=max(j[20,1]-j[16,1],j[21,1]-j[17,1]);changed=False
  if self.phase=='await_raise':
   self.up=self.up+1 if signal>.15 else 0
   if self.up>=3:self.phase='await_lower';self.events.append(dict(event='raised_proxy',frame=len(self.frames)));changed=True
  elif self.phase=='await_lower':
   self.down=self.down+1 if signal<-.25 else 0
   if self.down>=3:self.phase='settling';self.events.append(dict(event='lowered_proxy',frame=len(self.frames)));changed=True
  if self.phase in {'settling','complete_proxy'} and len(self.frames)>1:
   prev=np.asarray(self.frames[-2].joints);v=np.linalg.norm((j-prev)*20,axis=-1)
   physical=bool(v[0]<=.08 and v.mean()<=.20 and v[[7,10,8,11]].max()<=.20 and j[[7,10,8,11],1].min()>=-.01)
   self.stable=self.stable+1 if physical else 0
   if self.stable>=6:
    if self.phase!='complete_proxy':self.events.append(dict(event='settled_proxy',frame=len(self.frames)));changed=True
    self.phase='complete_proxy'
   else:self.phase='settling'
  return changed
 def snapshot(self):return dict(kind=self.kind,phase=self.phase,events=self.events,stable_frames=self.stable,semantic_ground_truth=False)
