from asynchandoff.paths import resolve_path as _release_path
"""Registered content-locked core; bridge math imported verbatim from R158."""
from pathlib import Path
import ast,textwrap,copy,threading,time
B=Path(str(_release_path('workspace', '')))
def helpers(head):
 import torch,numpy as np
 from research_v16_recovery.humanml_pipeline.contracts import Frame
 from research_v16_recovery.humanml_pipeline.motion_integrity import verify_target_content
 from research_v16_recovery.humanml_pipeline.native_boundary_basis import decode_kinematic_gap,interior_envelope
 from research_v154_boundary_overlap.overlap_v3 import gate
 source=(B/'research_v158_source_residual/content_locked_probe.py').read_text();tree=ast.parse(source);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main');wanted={}
 for n in ast.walk(main):
  if isinstance(n,ast.FunctionDef)and n.name in ['bridge','packet']:wanted[n.name]=textwrap.dedent(ast.get_source_segment(source,n))
 assert set(wanted)=={'bridge','packet'}
 ns=dict(torch=torch,np=np,head=head,Frame=Frame,decode_kinematic_gap=decode_kinematic_gap,interior_envelope=interior_envelope,gate=gate,verify_target_content=verify_target_content,__package__='research_v158_source_residual')
 for s in wanted.values():exec(compile(s,'R158_verbatim_bridge','exec'),ns)
 return ns['bridge'],ns['packet']
def clone(fd,batcher=None):
 actor=copy.copy(fd);actor.vae=copy.deepcopy(fd.vae);actor.vae.clear_cache();actor.lock=threading.RLock();actor.session=None
 if batcher is not None:actor._velocity=batcher.velocity
 return actor

def execute(actor,bridge,packet,source,source_joints,text,seed,*,history=None,on_pending=None,on_entry=None,on_exit=None,exit_text=None,on_refresh=None):
 import numpy as np
 from research_v16_recovery.runtime_api_v16 import default_initial_history
 from research_v16_recovery.humanml_pipeline.contracts import Frame
 from research_v79_prefix_pruning.pruning import prefix_necessary_audit
 goal=tuple(Frame(tuple(map(tuple,j)),tuple(x),'registered_GPT3_source')for x,j in zip(source,source_joints));h=tuple(default_initial_history())if history is None else tuple(history)
 response=();entry_bridge=();target=();outlet=();attempts=[];entered=False;exit_passed=False;start=time.monotonic();entry_ready=None;refresh_count=0
 for retry in range(5):
  for gap in [4,6,8,12,16,24,32]:
   for style in [connector_style]:
    b,t,a=bridge(actor,h,goal,gap,style);attempts.append(dict(response_frames=len(response),gap=gap,style=style,entry=a))
    if a['passed']:entered=True;entry_bridge=b;target=t;break
   if entered:break
  if entered or retry==4:break
  if on_refresh is not None:
   refreshed=on_refresh()
   if refreshed is None:break
   h=tuple(refreshed);refresh_count+=1;attempts[-1]['boundary_refreshed']=True;continue
  p=packet(actor,h,text,seed,8);a=prefix_necessary_audit(h,p);attempts[-1]['FD_response_audit']=a
  if not a['passed']:break
  if on_pending is not None:on_pending(p)
  h+=p;response+=p
 fd_response_frames=len(response)
 if entered:
  h+=entry_bridge;response+=entry_bridge;assert len(target)==len(goal)
  assert np.array_equal(np.asarray([f.native263 for f in target]),source)
  entry_ready=time.monotonic()-start
  if on_entry is not None:on_entry(entry_bridge,target)
  fresh=packet(actor,h+target,exit_text or text,seed+100000,32);exit_audits=[]
  if exit_mode=='raw':
   outlet=fresh;exit_passed=True # intervention: no exit gate; not a smoothness success
  else:
   for style in [connector_style]:
    b,t,a=bridge(actor,h+target,fresh[16:],16,style);exit_audits.append(dict(style=style,audit=a))
    if a['passed']:outlet=b+t;exit_passed=True;break
  if on_exit is not None:on_exit(outlet,exit_passed)
 else:
  static=np.asarray(h[-1].native263,np.float32).copy();static[:3]=0;static[193:259]=0;target=tuple(Frame(h[-1].joints,tuple(static),'pending_static')for _ in range(len(goal)));exit_audits=[]
 emitted=response+target+outlet;ex=np.asarray([f.native263 for f in emitted],np.float32);ej=np.asarray([f.joints for f in emitted],np.float32)
 if response and not entered:ex[len(response)-1,:3]=0;ex[len(response)-1,193:259]=0
 return dict(features=ex,joints=ej,target_features=np.asarray([f.native263 for f in target],np.float32),target_joints=np.asarray([f.joints for f in target],np.float32),source_features=source,source_joints=source_joints,result=dict(entered=entered,full_target_appended=entered,source_length=len(goal),played_target_frames_offline=len(goal)if entered else 0,source_frame_indices=list(range(len(response),len(response)+len(goal)))if entered else [],target_native_byte_exact=bool(entered),FD_response_frames=fd_response_frames,external_refresh_steps=refresh_count,entry_bridge_frames=len(entry_bridge),exit_bridge_passed=exit_passed,entry_attempts=attempts,exit_attempts=exit_audits,compute_wall_s=time.monotonic()-start,entry_ready_compute_s=entry_ready,online_latency_valid=False))
