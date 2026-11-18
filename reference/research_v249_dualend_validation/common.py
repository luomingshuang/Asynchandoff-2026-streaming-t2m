from asynchandoff.paths import resolve_path as _release_path
from pathlib import Path
import json,hashlib
B=Path(str(_release_path('workspace', '')));R=B/'research_v249_dualend_validation';T=B/'research_v248_jerk_connector'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def heads():
 import torch
 from research_v196_semantic_connector.model import Connector as Old,bridge_factory
 from research_v248_jerk_connector.model import Connector as New
 p=B/'research_v216_semantic_connector/semantic_no_attention/best.pt';assert sha(p)=='c49b0d746f61173f14299a873ac5aa9cbe4f962574defa2e12b8f2babca81a20';s=torch.load(p,map_location='cpu',weights_only=True)['model'];m=Old(s['mean'],s['std']);m.load_state_dict(s);m.eval().requires_grad_(False)
 out=[dict(name='analytic',style='analytic',model=m,SHA256=sha(p)),dict(name='C49',style='learned',model=m,SHA256=sha(p))];excluded=[]
 for name in ['loss_only','c2_window']:
  meta=json.loads((T/name/'complete.json').read_text());p=T/name/'best.pt'
  if not meta['qualified']or not p.exists():excluded.append(dict(name=name,reason='no validation-qualified checkpoint'));continue
  ck=torch.load(p,map_location='cpu',weights_only=True);assert ck['validation']['eligible'];s=ck['model'];m=New(s['mean'],s['std']);m.load_state_dict(s);m.eval().requires_grad_(False);out.append(dict(name=name,style='learned',model=m,SHA256=sha(p),smooth_mix=float(m.smooth_mix),selected_step=ck['step']))
 return out,excluded
