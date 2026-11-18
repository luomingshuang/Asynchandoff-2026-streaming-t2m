"""Finite analytic search, short physical precheck, full frozen admission gate.

No target resampling, trimming, Y repair or learned weights. A short precheck
may reject a candidate, but only a full original source/native audit admits it.
"""
import time
import numpy as np
import torch
from .decoder import decode_candidate
from research_v16_recovery.humanml_pipeline.contracts import Frame
from research_v16_recovery.humanml_pipeline.content_handoff_loop import verify_bridge_seam

RESCUE=[('jet1',dict(length_power=1.,jet_blend=True)),
        ('jet4',dict(length_power=4.,jet_blend=True)),
        ('jet8',dict(length_power=8.,jet_blend=True)),
        ('stance8',dict(length_power=8.,jet_blend=False))]

def solve(fd,history,goal,start,gaps):
    h=tuple(history[-13:]);source=goal.frames[start:]
    if goal.fps!=20 or len(h)!=13 or len(source)<13:raise ValueError('requires native20Hz target and thirteen-frame endpoint contexts')
    hf=np.asarray([f.native263 for f in h],dtype=np.float32);gf=np.asarray([f.native263 for f in source],dtype=np.float32)
    ht=torch.from_numpy(hf)[None];gt=torch.from_numpy(gf[:13])[None];reports=[];baseline=[];last=None
    def frames(mid,short):
        g=len(mid);allframes=fd._frames(np.concatenate([hf,mid,gf[:6]if short else gf]),h,'analytic_kinematic_bridge'if name=='original'else'analytic_admission_search')
        tail=tuple(Frame(f.joints,o.native263,'authoritative_T2M_content')for f,o in zip(allframes[13+g:],source))
        return allframes[13:13+g],tail
    for name,options in [('original',{})]+RESCUE:
        if name!='original':
            options=dict(options,support_mode='bounded',support_floor=-.005,endpoint_velocity=name!='stance8',joint_floor=-.008)
        for gap in gaps:
            begin=time.monotonic()
            with torch.inference_mode():mid=decode_candidate(ht,gt,gap_frames=gap,**options)[0].numpy()
            bridge,tail=frames(mid,True);screen=verify_bridge_seam(h,bridge,tail,physical_only=True)
            record=dict(variant=name,gap_frames=gap,screen_passed=screen['passed'],checks=screen['checks'])
            if screen['passed']:
                bridge,tail=frames(mid,False);audit=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
                record.update(full_passed=audit['passed'],checks=audit['checks'])
                if audit['passed']:
                    record['compute_s']=time.monotonic()-begin;reports.append(record)
                    audit.update(analytic_rescue=name!='original',analytic_candidate=name,bridge_candidate_search=reports,
                        bridge_gap_search=baseline+[dict(gap_frames=gap,passed=True,checks=audit['checks'],compute_s=record['compute_s'])]if name=='original'else baseline,
                        physical_short_screen_frames=6,full_source_and_native_gate=True)
                    return bridge,tail,audit
            record['compute_s']=time.monotonic()-begin;reports.append(record)
            if name=='original':baseline.append(dict(gap_frames=gap,passed=False,checks=record['checks'],compute_s=record['compute_s']))
            last=(mid,name,gap)
    mid,name,gap=last;bridge,tail=frames(mid,False);audit=verify_bridge_seam(h,bridge,tail,source_goal=goal,target_start=start)
    # Every accepting return has a full original gate, including this final fallback.
    audit.update(analytic_rescue=name!='original'and audit['passed'],analytic_candidate=name,bridge_candidate_search=reports,bridge_gap_search=baseline,full_source_and_native_gate=True)
    return bridge,tail,audit
