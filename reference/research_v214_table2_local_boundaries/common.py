from asynchandoff.paths import resolve_path as _release_path
from pathlib import Path
import json,hashlib
B=Path(str(_release_path('workspace', '')));R=B/'research_v214_table2_local_boundaries';C=B/'research_v149_official_batch_framework'
ARCHIVES={'motiongpt3':B/'research_v159_gpt3_full/quality_v2/r00','motionhiflow':B/'research_v160_three_teacher_full/motionhiflow/quality/r00','salad':B/'research_v161_salad_bridge_repair/salad/quality/r00'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def plan():return json.loads((C/'official_data/plan_00.json').read_text())['rows'][:128]
def load(provider,q):
 import numpy as np
 p=ARCHIVES[provider]/f'q{q["index"]:05d}.npz';d=json.loads(p.with_suffix('.json').read_text());assert d['query']==q and sha(p)==d['raw_SHA256'];z=np.load(p)
 original=C/'official_batch_quality'/provider/'r00'/p.name
 assert np.array_equal(z['source_features'],np.load(original)['source_features'])
 return z,d
def equal(x,n):
 import numpy as np
 if len(x)>=n:return x[:n].copy()
 # Only diagnostic/fallback padding; never truncate a source body during execution.
 tail=np.repeat(x[-1:],n-len(x),axis=0);tail[:,:3]=0;tail[:,193:259]=0
 return np.concatenate([x,tail])
