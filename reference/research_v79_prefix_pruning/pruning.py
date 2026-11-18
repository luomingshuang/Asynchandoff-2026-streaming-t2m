import numpy as np

def prefix_necessary_audit(history,proposed):
    """A violated maximum/pointwise prefix constraint cannot be fixed by appending.

    Do NOT prune on average bone RMS or average slide: a longer low-error suffix
    can dilute those aggregates. No new threshold or alternate accept condition.
    """
    h=tuple(history[-13:]);p=tuple(proposed)
    if not p:return dict(passed=True,checks={})
    j=np.asarray([f.joints for f in h+p],float);H=len(h)
    if H<3 or not np.isfinite(j).all():return dict(passed=False,checks={'finite_history':False})
    a=np.linalg.norm(np.diff(j,2,axis=0)*400,axis=-1)[H-2:]
    k=np.linalg.norm(np.diff(j,3,axis=0)*8000,axis=-1)[H-3:]
    checks=dict(all_new_joints_above_minus1cm=bool(j[H:,:,1].min()>=-.01),
        future_mean_joint_acc_le25=bool(a.mean(-1).max()<=25),future_root_acc_le25=bool(a[:,0].max()<=25),
        future_mean_joint_jerk_le800=bool(k.mean(-1).max()<=800))
    return dict(passed=all(checks.values()),checks=checks)
