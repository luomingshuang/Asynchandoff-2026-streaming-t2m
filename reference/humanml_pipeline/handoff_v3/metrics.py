"""Bridge-local metrics; source-internal stencils excluded."""
import numpy as np

def measure(h,b,g):
    from research_v85_contact_root.solver import controlled_stencils
    a=controlled_stencils(h,b,g)
    j=np.asarray([f.joints for f in tuple(h[-1:])+tuple(b)+tuple(g[:1])],float)[:,[7,10,8,11]]
    low=(j[:-1,:,1]<.05)&(j[1:,:,1]<.05);speed=np.linalg.norm(np.diff(j,axis=0)[...,[0,2]],axis=-1)*20
    return dict(jerk=a['controlled_joint_jerk_max'],joint_acc=a['controlled_joint_acc_max'],root_acc=a['controlled_root_acc_max'],
                lowfoot_speed=float(speed[low].mean())if low.any()else None,bridge_min_joint_y=float(np.asarray([f.joints for f in b])[:,:,1].min()))

