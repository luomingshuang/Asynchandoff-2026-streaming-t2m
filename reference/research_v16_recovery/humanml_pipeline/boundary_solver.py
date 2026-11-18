"""Inference-only endpoint constraints. No model-weight updates or evaluator reward.
Operates on a generated gap's latent, observed history and generated target.
"""
import torch
PARENTS=(-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19)
def recover263(x):
 """Differentiable official relative-root HumanML reconstruction, B,T,263."""
 zero=torch.zeros_like(x[...,:1,0]);a=torch.cumsum(torch.cat([zero,x[...,:-1,0]],-1),-1);c=torch.cos(2*a);s=torch.sin(2*a)
 v=torch.cat([torch.zeros_like(x[...,:1,1:3]),x[...,:-1,1:3]],-2)
 root=torch.stack([torch.cumsum(c*v[...,0]-s*v[...,1],-1),x[...,3],torch.cumsum(s*v[...,0]+c*v[...,1],-1)],-1)
 local=x[...,4:67].reshape(*x.shape[:-1],21,3);xx=c[...,None]*local[...,0]-s[...,None]*local[...,2]+root[...,None,0];zz=s[...,None]*local[...,0]+c[...,None]*local[...,2]+root[...,None,2]
 return torch.cat([root.unsqueeze(-2),torch.stack([xx,local[...,1],zz],-1)],-2)
def solve_gap(vae,latent,history,target,gap_tokens=4,iterations=24,lr=.04):
 """Fixed last iterate, 24 Adam steps of gap latent only; frozen VAE required."""
 if any(p.requires_grad for p in vae.parameters()):raise ValueError('VAE must remain frozen')
 if iterations!=24:raise ValueError('registered inference solve budget is 24')
 H=(history.shape[1]-1)//4+1;G=gap_tokens;original=latent[:,H:H+G].detach();z=original.clone().requires_grad_(True);opt=torch.optim.Adam([z],lr=lr);history=history.detach();target=target.detach();trace=[]
 ref=recover263(torch.cat([history,target],1));parents=torch.tensor(PARENTS[1:],device=z.device);refbones=torch.linalg.vector_norm(ref[:,:,1:]-ref[:,:,parents],dim=-1).median(1).values.detach()
 for k in range(iterations):
  opt.zero_grad(set_to_none=True);whole=torch.cat([latent[:,:H].detach(),z,latent[:,H+G:].detach()],1);vae.clear_cache();decoded=vae.decode(whole);mid=decoded[:,history.shape[1]:history.shape[1]+G*4];features=torch.cat([history,mid,target],1);j=recover263(features);dd=j[:,2:]-2*j[:,1:-1]+j[:,:-2];left=history.shape[1];right=left+G*4
  # Second differences straddling each actual emitted seam, in meters/frame².
  seam=torch.cat([dd[:,left-2:left+1],dd[:,right-2:right+1]],1);edge=(seam/.01).square().mean();bones=torch.linalg.vector_norm(j[:,left:right,1:]-j[:,left:right,parents],dim=-1);bone=((bones-refbones[:,None])/.02).square().mean();prior=(z-original).square().mean();loss=edge+.1*bone+.01*prior
  if not torch.isfinite(loss):raise RuntimeError('nonfinite boundary objective')
  loss.backward()
  if z.grad is None or not torch.isfinite(z.grad).all():raise RuntimeError('invalid latent gradient')
  torch.nn.utils.clip_grad_norm_([z],1.);opt.step();trace.append(dict(iteration=k+1,loss=float(loss.detach()),edge=float(edge.detach()),bone=float(bone.detach()),prior=float(prior.detach())))
 with torch.no_grad():
  whole=torch.cat([latent[:,:H],z.detach(),latent[:,H+G:]],1);vae.clear_cache();decoded=vae.decode(whole);mid=decoded[:,history.shape[1]:history.shape[1]+G*4]
 if any(p.grad is not None for p in vae.parameters()):raise RuntimeError('model unexpectedly received gradient')
 return mid.detach(),trace,z.detach()
