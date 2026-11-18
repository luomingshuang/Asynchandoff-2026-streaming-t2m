from asynchandoff.paths import resolve_path as _release_path
"""Frozen-FD train/val boundary capture; no official test text or motion loaded.
One worker per existing T2M cache, same role-agnostic connector training interface.
"""
from pathlib import Path
import os,json,hashlib,traceback,argparse
B=Path(str(_release_path('workspace', '')));R=B/'research_v200_fd_domain';C=B/'research_v158_source_residual/teacher_train_pairs';D=Path(str(_release_path('data', 'HumanML3D')))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 q=Path(p).with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def main(provider,gpu):
 out=R/'capture'/provider;out.mkdir(parents=True,exist_ok=True)
 records=[r for r in json.loads((C/'manifest.json').read_text())['records']if r['backend']==provider];assert len(records)==288
 test={n.lstrip('M')for n in (D/'test.txt').read_text().split()};assert all(r['name'].lstrip('M')not in test for r in records)
 from research_v40_extended_comparison.admission import yieldable_gpu,IsolationMonitor
 (out/'admission').mkdir(exist_ok=True)
 with yieldable_gpu(out/'admission',gpus=(gpu,))as receipt:
  save(out/'admission/receipt.json',receipt)
  import numpy as np,torch
  torch.set_num_threads(1)
  from research_v16_recovery.runtime_api_v16 import NativeHumanMLFD
  from research_v180_radar128.fd_adapter import OfficialStream
  from research_v159_gpt3_full.core import clone,helpers
  from research_v16_recovery.humanml_pipeline.native_boundary_basis import decode_kinematic_gap
  fd=NativeHumanMLFD();_,packet=helpers(None)
  registration=dict(provider=provider,GPU=gpu,N=288,split_counts={'train':256,'val':32},teacher_weights_trainable=0,FD_weights_trainable=0,source='existing frozen T2M train/val cache',test_caption_or_motion_loaded=False,entry_FD_frames=[8,16],exit_FD_frames=32,exit_retained_frames=16,exit_conditioning='FD history + analytic K8 + full immutable T2M source, native causal suffix <=129',entry_source_crop=80,exit_source=16,no_physical_failure_filtering=True,modes=['persistent','finite','stop'],FD=fd.runtime_configuration,source_code_SHA256=sha(__file__))
  rp=out/'registration.json'
  if rp.exists():assert json.loads(rp.read_text())==registration
  else:rp.write_text(json.dumps(registration,indent=2))
  done=[]
  with IsolationMonitor(receipt['UUID'],out,0),torch.inference_mode():
   for i,record in enumerate(records):
    p=out/f'q{i:04d}.npz';mp=p.with_suffix('.json')
    if mp.exists():
     meta=json.loads(mp.read_text());assert sha(p)==meta['raw_SHA256']and meta['source_record']==record;done.append(meta);continue
    assert not p.exists(),'Uncommitted raw capture retained, inspect before retry';assert sha(C/record['path'])==record['SHA256'];source=np.load(C/record['path']).astype(np.float32);assert source.shape==(112,263)
    seed=200000+int(hashlib.sha256((record['name']+record['text']).encode()).hexdigest()[:8],16)%1000000000
    stream=OfficialStream(fd,seed);initial=stream.prime();response=[];need=8 if i%2==0 else 16
    while len(response)<need:response.extend(stream.step(record['text']))
    incoming_h=tuple((list(initial)+response)[-13:]);hf=np.asarray([f.native263 for f in incoming_h],np.float32)
    mid=decode_kinematic_gap(torch.from_numpy(hf)[None],torch.from_numpy(source)[None],None,gap_frames=8,hard_boundary=True,use_stance_velocity=True)[0].numpy();actor=clone(fd);placed=tuple(actor._frames(np.concatenate([hf,mid,source]),incoming_h,'training_source_transfer'));history=placed[-129:];assert len(history)==129
    assert np.array_equal(np.asarray([f.native263 for f in placed[21:]],np.float32),source)
    mode=['persistent','finite','stop'][i%3];tail_text=record['text']if mode=='persistent'else('a person stands still with arms relaxed at their sides.'if mode=='finite'else'a person slows down, stops, and stands still.')
    actor.session=None;fresh=packet(actor,history,tail_text,seed+30000000,32);ff=np.asarray([f.native263 for f in fresh],np.float32);assert ff.shape==(32,263)and np.isfinite(ff).all()
    payload=dict(entry_history=hf,source=source,exit_history=np.asarray([f.native263 for f in history[-13:]],np.float32),exit_future=ff[16:],FD_full=ff)
    assert all(np.isfinite(x).all()for x in payload.values());np.savez_compressed(p,**payload)
    meta=dict(provider=provider,index=i,source_record=record,split=record['split'],name=record['name'],mode=mode,seed=seed,source_native_exact=True,raw_SHA256=sha(p),raw_path=str(p.relative_to(R)));save(mp,meta);done.append(meta)
    save(out/'progress.json',dict(completed=len(done),N=288,last_index=i));save(out/'manifest.json',done)
  save(out/'manifest.json',done);save(out/'complete.json',dict(N=288,source_exact=True,train256_val32=True,test_used=False))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--provider',required=True);ap.add_argument('--gpu',type=int,required=True);a=ap.parse_args()
 try:main(a.provider,a.gpu)
 except BaseException:
  r=R/'capture'/a.provider;r.mkdir(parents=True,exist_ok=True);save(r/'failure.json',dict(error=traceback.format_exc()));raise
