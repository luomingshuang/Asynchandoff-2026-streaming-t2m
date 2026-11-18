"""Hard endpoint base + learned contraction toward source inside boundary slots."""
import torch
from torch import nn
from research_v16_recovery.humanml_pipeline.native_boundary_basis import decode_kinematic_gap,interior_envelope
from .model import complete_velocity
class Model(nn.Module):
 def __init__(self,mean,std,width=64):
  super().__init__();self.register_buffer('mean',torch.as_tensor(mean).float());self.register_buffer('std',torch.as_tensor(std).float().clamp_min(.001))
  self.net=nn.Sequential(nn.Linear(263*3,width),nn.SiLU(),nn.Linear(width,4));nn.init.zeros_(self.net[-1].weight);nn.init.constant_(self.net[-1].bias,-6.)
 def forward(self,source,history,future,boundary=8,analytic=False):
  B,T,D=source.shape;k=boundary
  if T<2*k+13:raise ValueError('Need >=29 frames for K8, protected context')
  # Base is detached: learned parameters only control a bounded contraction.
  with torch.no_grad():
   first=decode_kinematic_gap(history,source[:,k:],None,gap_frames=k,hard_boundary=True,use_stance_velocity=True)
   body=torch.cat([first,source[:,k:-k]],1)
   last=decode_kinematic_gap(torch.cat([history,body],1),future,None,gap_frames=k,hard_boundary=True,use_stance_velocity=True)
   base=torch.cat([body,last],1)
  norm=lambda x:((x-self.mean)/self.std).clamp(-10,10)
  context=torch.cat([norm(history[:,-1]),norm(source).mean(1),norm(future[:,0])],-1);alpha=torch.sigmoid(self.net(context))
  if analytic:alpha=torch.zeros_like(alpha)
  group=torch.cat([alpha[:,:1].expand(-1,3),alpha[:,1:2],alpha[:,2:3].expand(-1,63),alpha[:,3:4].expand(-1,126)],-1)[:,None]
  contact_mask=source.new_ones(193);contact_mask[:4]=0
  for joint in [0,1,3,4,6,7,9,10]:contact_mask[4+3*joint:4+3*(joint+1)]=0
  group=group*contact_mask[None,None]
  env=interior_envelope(k,hard_boundary=True,device=source.device,dtype=source.dtype);mask=source.new_zeros(B,T,1);mask[:,:k]=env;mask[:,-k:]=env
  first193=base[:,:,:193]+mask*group*(source[:,:,:193]-base[:,:,:193])
  native=torch.cat([first193,base[:,:,193:]],-1);native=complete_velocity(native,base)
  # Preserve original middle including original, possibly learned velocity fields.
  native=torch.cat([native[:,:k],source[:,k:T-k-1],native[:,T-k-1:]],1)
  return dict(native=native,alpha=alpha,protected_body_slice=(k,T-k-1))
