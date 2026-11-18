"""Fixed-duration handoff: edit only boundary slots, reserve tail before playback."""
import numpy as np
import torch
from research_v16_recovery.humanml_pipeline.native_boundary_basis import decode_kinematic_gap
from research_v16_recovery.humanml_pipeline.content_handoff_loop import verify_bridge_seam
from research_v16_recovery.humanml_pipeline.motion_integrity import verify_target_content
from humanml_pipeline.handoff_v3.metrics import measure

def patch(head,left,right,k,style):
 h=torch.as_tensor(np.asarray([f.native263 for f in left[-13:]],np.float32))[None]
 g=torch.as_tensor(np.asarray([f.native263 for f in right[:13]],np.float32))[None]
 with torch.inference_mode():
  if style=='learned':
   if k not in (8,12) or min(len(left),len(right))<13:raise ValueError('Learned head requires K8/K12 and 13-frame contexts')
   out=head.predict(h,g,k)
   return decode_kinematic_gap(h,g,out['residual'],gap_frames=k,hard_boundary=True,use_stance_velocity=True,length_mode='smooth_endpoint')[0].numpy()
  if style=='analytic':return decode_kinematic_gap(h,g,None,gap_frames=k,hard_boundary=True,use_stance_velocity=True,length_mode='smooth_endpoint')[0].numpy()
  raise ValueError(style)
def gate(history,bridge,future):
 a=verify_bridge_seam(history,bridge,future,physical_only=True);m=measure(history,bridge,future)
 a['checks'].update(controlled_joint_acc_le25=m['joint_acc']<=25,controlled_root_acc_le25=m['root_acc']<=25,controlled_joint_jerk_le800=m['jerk']<=800,all_bridge_joints_above_minus1cm=m['bridge_min_joint_y']>=-.01)
 a.update(passed=all(a['checks'].values()),metrics=m)
 return a

def prepare_entry(fd,head,history,source,style='learned',boundary_frames=8):
 """Do not play reserved tail. FD is prefetched from the committed prefix only."""
 h=tuple(history[-13:]);s=tuple(source);L=len(s)
 if len(h)<13 or L<16:raise ValueError('Need 13 history frames and >=16 source frames')
 # Short clips cannot supply trained 13-frame contexts around two K8 slots.
 # They use an explicitly labelled analytic fallback, never a fabricated learned run.
 if boundary_frames not in (8,12):raise ValueError('Only preregistered 8/12 boundary slots')
 if boundary_frames==12 and L<37:raise ValueError('K12 needs >=37 frames to retain 13-frame body')
 k=boundary_frames if L>=29 else min(6,(L-4)//2)
 effective=style if L>=29 else 'analytic'
 mid=patch(head,h,s[k:],k,effective)
 features=np.concatenate([np.asarray([f.native263 for f in h]),mid,np.asarray([f.native263 for f in s[k:]])])
 frames=tuple(fd._frames(features,h,'R154_entry_overlap'))[13:]
 audit=gate(h,frames[:k],frames[k:]);assert len(frames)==L
 assert np.array_equal(np.asarray([f.native263 for f in frames[k:]]),np.asarray([f.native263 for f in s[k:]]))
 return dict(history=h,source=s,target=frames,k=k,style=effective,entry_audit=audit,prefix_to_play=h+frames[:-k],reserved_tail=frames[-k:],target_duration=L)

def finalize_exit(fd,head,prepared,continuation):
 """Replace reserved final K target slots; middle stays exact, no inserted frames."""
 p=prepared;h=p['history'];s=p['source'];t=p['target'];k=p['k'];c=tuple(continuation)
 if len(c)<13:raise ValueError('Need >=13 prefetched FD frames, no fixed idle substitution')
 left=h+t[:-k];mid=patch(head,left,c,k,p['style'])
 features=np.concatenate([np.asarray([f.native263 for f in left]),mid,np.asarray([f.native263 for f in c])])
 allframes=tuple(fd._frames(features,h,'R154_dual_overlap'));target=allframes[13:13+len(s)];future=allframes[13+len(s):]
 exit_audit=gate(allframes[:13+len(s)-k],target[-k:],future)
 native=np.asarray([f.native263 for f in target]);original=np.asarray([f.native263 for f in s]);assert len(target)==len(s)
 assert np.array_equal(native[k:-k],original[k:-k])
 content=verify_target_content(s[k:-k],target[k:-k]);assert content['passed'] if 'passed'in content else all(content['checks'].values())
 return dict(target=target,continuation=future,accepted=bool(p['entry_audit']['passed']and exit_audit['passed']),audit=dict(entry=p['entry_audit'],exit=exit_audit,middle_content=content,body_native_byte_exact=True,target_duration_preserved=True,only_first_last_K_editable=k,reserved_tail_not_yet_played=True,shared_entry_exit_weights=True,short_clip_analytic_fallback=p['style']=='analytic'))
