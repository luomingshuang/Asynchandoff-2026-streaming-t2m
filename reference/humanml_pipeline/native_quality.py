from asynchandoff.paths import resolve_path as _release_path
"""Frozen FD263 evaluator; text-query32-motion retrieval, no reward/GT needed."""
from pathlib import Path
import sys,hashlib
import numpy as np
import torch

class NativeQuality:
 def __init__(self):
  v5_py=str(Path(__file__).resolve().parent.parent/'assets/v5_python')
  if v5_py not in sys.path:sys.path.insert(0,v5_py)
  sys.path.insert(0,str(_release_path('fd', '')))
  from omegaconf import OmegaConf
  from metrics.t2m import T2MMetrics
  cfg=OmegaConf.load(str(_release_path('fd', 'configs/ldf.yaml')));cfg.dirs=dict(deps=str(_release_path('deps', '')),raw_data=str(_release_path('data', '')),outputs=str(_release_path('fd_outputs', '')));self.ev=T2MMetrics(cfg.metrics.t2m).cpu().eval()
 def tokens(self,tokens):
  tokens=list(tokens);n=self.ev.cfg.wordvectorizer.max_text_len
  if len(tokens)<n:
   tokens=['sos/OTHER']+tokens+['eos/OTHER'];length=len(tokens);tokens+=['unk/OTHER']*(n+2-length)
  else:tokens=['sos/OTHER']+tokens[:n]+['eos/OTHER'];length=len(tokens)
  return tokens,length
 @torch.inference_mode()
 def text(self,tokens):
  toks,length=self.tokens(tokens);pairs=[self.ev.w_vectorizer[v] for v in toks];w=torch.from_numpy(np.stack([v[0] for v in pairs]).astype(np.float32))[None];p=torch.from_numpy(np.stack([v[1] for v in pairs]).astype(np.float32))[None];return self.ev.t2m_textencoder(w,p,torch.tensor([length])).flatten(1)[0].numpy().copy()
 @torch.inference_mode()
 def motion(self,features):
  x=torch.as_tensor(features).float()[None];return self.ev.get_motion_embeddings(x,[x.shape[1]])[0].numpy().copy()
 @torch.inference_mode()
 def parity(self,features,tokens):
  x=torch.as_tensor(features).float()[None];t=self.text(tokens);m=self.motion(features);self.ev.update(x,x,[len(features)],[len(features)],[tokens]);et=self.ev.text_embeddings[-1][0].numpy();em=self.ev.recmotion_embeddings[-1][0].numpy();te=float(np.max(np.abs(t-et)));me=float(np.max(np.abs(m-em)));self.ev.reset()
  if te>1e-6 or me>1e-6:raise RuntimeError('native evaluator parity mismatch')
  return dict(text_embedding_max_error=te,motion_embedding_max_error=me,GT_metrics_computed=False,reference_placeholder_only_in_this_parity_check=True)

def retrieval(text,motion):
 from metrics.tools.utils import euclidean_distance_matrix,calculate_top_k
 t=torch.as_tensor(text).float();m=torch.as_tensor(motion).float()
 if t.shape!=m.shape or len(t)!=32 or not torch.isfinite(t).all() or not torch.isfinite(m).all():raise ValueError('exactly32 finite paired vectors in a fixed32way pool required')
 dist=euclidean_distance_matrix(t,m);order=torch.argsort(dist,dim=1);hit=calculate_top_k(order,top_k=3);ranks=(order==torch.arange(32)[:,None]).nonzero()[:,1]+1
 return dict(RTop1=float(hit[:,0].float().mean()),RTop2=float(hit[:,1].float().mean()),RTop3=float(hit[:,2].float().mean()),Matching=float(dist.diag().mean()),ranks=ranks.tolist(),hits=hit.tolist(),direction='text query ->32 generated-motion candidates')
