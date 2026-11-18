"""Source anchored residual; no root trajectory editing, exact protected body."""
import torch
from research_v157_semantic_retention.source_anchored import SourceAnchoredBoundary
from research_v16_recovery.humanml_pipeline.boundary_solver import recover263

def complete_velocity(native,source):
 # Change derived velocities by the geometrical DELTA, preserving the source's
 # original representation at identity. One frame before the exit is editable.
 def velocity(x):
  world=recover263(x);angle=2*torch.cumsum(torch.cat([x.new_zeros(len(x),1),x[:,:-1,0]],1),1)
  d=world[:,1:]-world[:,:-1];c=angle[:,:-1].cos()[:,:,None];s=angle[:,:-1].sin()[:,:,None]
  v=torch.stack([c*d[...,0]+s*d[...,2],d[...,1],-s*d[...,0]+c*d[...,2]],-1).flatten(2)
  return torch.cat([v,v.new_zeros(len(x),1,66)],1)
 delta=velocity(native)-velocity(source)
 return torch.cat([native[:,:,:193],source[:,:,193:259]+delta,source[:,:,259:]],-1)
class Model(SourceAnchoredBoundary):
 def forward(self,source,history,future,boundary=8):
  out=super().forward(source,history,future,boundary);out['native']=complete_velocity(out['native'],source)
  out['protected_body_slice']=(boundary,source.shape[1]-boundary-1)
  return out
