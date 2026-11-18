"""Same immutable source and frozen gate; only bridge root reconciliation differs."""
import time
import numpy as np
from .root_fit import reconcile

def controlled_stencils(history,bridge,tail):
    j=np.asarray([f.joints for f in tuple(history[-13:])+tuple(bridge)+tuple(tail[:3])],float)
    mask=np.zeros(len(j),bool);mask[13:13+len(bridge)]=True
    a=np.linalg.norm(np.diff(j,2,axis=0)*400,axis=-1);k=np.linalg.norm(np.diff(j,3,axis=0)*8000,axis=-1)
    ma=np.convolve(mask.astype(int),np.ones(3,dtype=int),'valid')>0;mk=np.convolve(mask.astype(int),np.ones(4,dtype=int),'valid')>0
    return dict(controlled_joint_acc_max=float(a[ma].mean(-1).max()),controlled_root_acc_max=float(a[ma,0].max()),
        controlled_joint_jerk_max=float(k[mk].mean(-1).max()),source_internal_stencils_excluded=True)

def solve(fd,history,goal,start,gaps,*,optimize_yaw=True,prior_strength=0.):
    import torch
    from research_v42_handoff_design.decoder import decode_candidate
    from research_v42_handoff_design.solver import RESCUE
    from research_v16_recovery.humanml_pipeline.contracts import Frame
    from research_v16_recovery.humanml_pipeline.content_handoff_loop import verify_bridge_seam
    h=tuple(history[-13:]);source=goal.frames[start:];hf=np.asarray([f.native263 for f in h],np.float32);gf=np.asarray([f.native263 for f in source],np.float32)
    ht,gt=torch.from_numpy(hf)[None],torch.from_numpy(gf[:13])[None];reports=[];last=None
    def construct(mid,short):
        fs=fd._frames(np.concatenate([hf,mid,gf[:6]if short else gf]),h,'contact_reconciled_bridge')
        tail=tuple(Frame(f.joints,o.native263,'authoritative_T2M_content')for f,o in zip(fs[13+len(mid):],source))
        return fs[13:13+len(mid)],tail
    for name,options in [('original',{})]+RESCUE:
        if name!='original':options=dict(options,support_mode='bounded',support_floor=-.005,endpoint_velocity=name!='stance8',joint_floor=-.008)
        for gap in gaps:
            begin=time.monotonic()
            with torch.inference_mode():base=decode_candidate(ht,gt,gap_frames=gap,**options)[0].numpy()
            mid,fit=reconcile(hf,base,gf,optimize_yaw=optimize_yaw,prior_strength=prior_strength)
            bridge,tail=construct(mid,True);audit=verify_bridge_seam(h,bridge,tail,physical_only=True)
            record=dict(variant=name,gap_frames=gap,checks=audit['checks'],screen_passed=audit['passed'],compute_s=time.monotonic()-begin)
            if audit['passed']:
                bridge,tail=construct(mid,False);audit=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
                record.update(full_passed=audit['passed'],checks=audit['checks'])
                if audit['passed']:
                    reports.append(record);audit.update(contact_root=fit,bridge_candidate_search=reports,controlled_stencils=controlled_stencils(h,bridge,tail),source_edited=False)
                    return bridge,tail,audit
            reports.append(record);last=mid
    bridge,tail=construct(last,False);audit=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
    audit.update(bridge_candidate_search=reports,controlled_stencils=controlled_stencils(h,bridge,tail),source_edited=False)
    return bridge,tail,audit


def solve_augmented(fd,history,goal,start,gaps,*,optimize_yaw=True):
    """Retain original candidates; add root fits only for base-shape candidates.

    The frozen source/legacy gate is never relaxed. New fitted candidates also
    require controlled bridge acceleration/jerk and all-bridge-joint floor checks.
    Existing accepted originals retain their original admission definition.
    """
    import torch
    from research_v42_handoff_design.decoder import decode_candidate
    from research_v42_handoff_design.solver import RESCUE
    from research_v16_recovery.humanml_pipeline.contracts import Frame
    from research_v16_recovery.humanml_pipeline.content_handoff_loop import verify_bridge_seam
    h=tuple(history[-13:]);source=goal.frames[start:]
    if goal.fps!=20 or len(h)!=13 or len(source)<13:raise ValueError('Native20Hz endpoints required')
    hf=np.asarray([f.native263 for f in h],np.float32);gf=np.asarray([f.native263 for f in source],np.float32)
    ht,gt=torch.from_numpy(hf)[None],torch.from_numpy(gf[:13])[None];reports=[];last=None
    def construct(mid,short):
        fs=fd._frames(np.concatenate([hf,mid,gf[:6]if short else gf]),h,'analytic_contact_handoff')
        tail=tuple(Frame(f.joints,o.native263,'authoritative_T2M_content')for f,o in zip(fs[13+len(mid):],source))
        return fs[13:13+len(mid)],tail
    def test(mid,name,gap,new_fit=False):
        begin=time.monotonic();bridge,tail=construct(mid,True);a=verify_bridge_seam(h,bridge,tail,physical_only=True)
        record=dict(variant=name,gap_frames=gap,screen_passed=a['passed'],checks=a['checks'],root_fitted=new_fit)
        if a['passed']:
            bridge,tail=construct(mid,False);a=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
            if new_fit:
                controlled=controlled_stencils(h,bridge,tail)
                extra=dict(controlled_joint_acc_le25=controlled['controlled_joint_acc_max']<=25,
                    controlled_root_acc_le25=controlled['controlled_root_acc_max']<=25,
                    controlled_joint_jerk_le800=controlled['controlled_joint_jerk_max']<=800,
                    all_bridge_joints_above_minus1cm=bool(np.asarray([f.joints for f in bridge])[:,:,1].min()>=-.01))
                a['checks'].update(extra);a['controlled_stencils']=controlled;a['passed']=all(a['checks'].values())
            record.update(full_passed=a['passed'],checks=a['checks'])
        record['audit_s']=time.monotonic()-begin;reports.append(record)
        if a['passed']:
            a.update(bridge_candidate_search=list(reports),contact_root_mode=('joint_yaw_XZ'if optimize_yaw else'XZ_only')if new_fit else'original_retained',
                root_fitted=new_fit,source_edited=False,controlled_stencils=controlled_stencils(h,bridge,tail))
            return bridge,tail,a
        return None
    for name,options in [('original',{})]+RESCUE:
        if name!='original':options=dict(options,support_mode='bounded',support_floor=-.005,endpoint_velocity=name!='stance8',joint_floor=-.008)
        for gap in gaps:
            with torch.inference_mode():mid=decode_candidate(ht,gt,gap_frames=gap,**options)[0].numpy()
            accepted=test(mid,name,gap)
            if accepted:return accepted
            last=mid
            # Root planar edits cannot change bone lengths or joint heights.
            # Skip impossible repairs under those invariant screen failures.
            eligible=all(reports[-1]['checks'].get(k,False)for k in ['finite','foot_above_minus1cm','gap_bone_RMS_le2cm'])
            if name=='original'and eligible:
                fitted,_=reconcile(hf,mid,gf,optimize_yaw=optimize_yaw,prior_strength=0.)
                accepted=test(fitted,'contact_'+name,gap,True)
                if accepted:return accepted
    bridge,tail=construct(last,False);a=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
    a.update(bridge_candidate_search=reports,contact_root_mode='no_added_candidate_admitted',source_edited=False,
             controlled_stencils=controlled_stencils(h,bridge,tail),root_fitted=False)
    return bridge,tail,a
