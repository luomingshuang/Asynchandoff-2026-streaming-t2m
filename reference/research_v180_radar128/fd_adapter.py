"""Official FD step API, unmodified weights and streaming decoder."""
import numpy as np
class OfficialStream:
 def __init__(self,fd,seed):
  self.fd=fd;self.features=[];self.first=True
  fd.torch.manual_seed(seed);fd.vae.clear_cache();fd.model.cfg_scale=fd.cfg
  fd.model.init_generated(30,batch_size=1,num_denoise_steps=fd.steps)
 def step(self,text):
  f=self.fd
  with f.torch.inference_mode():
   z=f.model.stream_generate_step({'text':[text]},first_chunk=self.first)['generated']
   x=f.vae.stream_decode(z[0][None,:],first_chunk=self.first)[0].float().cpu().numpy();self.first=False
  x=np.atleast_2d(x);assert x.shape[1]==263 and np.isfinite(x).all()
  self.features.extend(x);return f._frames(np.asarray(self.features),source='official_FD_step')[-len(x):]
 def prime(self):
  out=[]
  while len(out)<13:out.extend(self.step('a person stands still with arms relaxed.'))
  assert len(out)==13,('Unexpected official decoder warm-start frame count',len(out))
  return tuple(out)
