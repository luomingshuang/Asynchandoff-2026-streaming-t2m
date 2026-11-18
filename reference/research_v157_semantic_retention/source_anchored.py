"""Untrained candidate: bounded source-relative boundary residual, identity init.
No text-score-based test-time selection. Must be trained/validated off test data.
"""
import torch
from torch import nn
class SourceAnchoredBoundary(nn.Module):
 def __init__(self,mean,std,width=64):
  super().__init__();self.register_buffer('mean',torch.as_tensor(mean).float());self.register_buffer('std',torch.as_tensor(std).float().clamp_min(.001))
  self.context=nn.Sequential(nn.Linear(263*3,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU());self.phase=nn.Linear(3,width);self.output=nn.Linear(width,193)
  nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
 def forward(self,source,history,future,boundary=8):
  if source.ndim!=3 or min(source.shape[1]-2*boundary,history.shape[1],future.shape[1])<2:raise ValueError('Insufficient body/context')
  B,T,D=source.shape;assert D==263
  norm=lambda x:((x-self.mean)/self.std).clamp(-10,10)
  contexts=torch.cat([norm(history[:,-1]),norm(source).mean(1),norm(future[:,0])],-1)
  t=torch.linspace(0,1,T,device=source.device,dtype=source.dtype);phase=torch.stack([t,torch.sin(torch.pi*t),torch.cos(torch.pi*t)],-1)
  raw=torch.tanh(self.output(self.context(contexts)[:,None]+self.phase(phase)[None]))
  # Protect root trajectory globally; all modifications are explicit source offsets.
  channels=source.new_ones(193);channels[:3]=0
  u=torch.arange(boundary,device=source.device,dtype=source.dtype)/(boundary-1)
  ramp=(1-u).square()*(1+2*u);envelope=source.new_zeros(T);envelope[:boundary]=ramp;envelope[-boundary:]=ramp.flip(0)
  scale=self.std[:193].clamp_max(.05);delta=raw*channels*scale*envelope[None,:,None]
  native=torch.cat([source[:,:,:193]+delta,source[:,:,193:]],-1)
  # Exact unchanged body, not merely a soft reconstruction penalty.
  native=torch.cat([native[:,:boundary],source[:,boundary:-boundary],native[:,-boundary:]],1)
  return dict(native=native,residual=delta,needs_kinematic_velocity_contact_reconstruction=True,untrained_candidate=True)
