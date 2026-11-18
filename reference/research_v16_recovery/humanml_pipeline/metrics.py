import numpy as np
def continuity(frames,boundary):
 j=np.asarray([f.joints for f in frames]);vel=np.diff(j,axis=0)*20;acc=np.linalg.norm(np.diff(j,2,axis=0)*400,axis=-1).mean(-1)
 return dict(root_step_m=float(np.linalg.norm(j[boundary,0]-j[boundary-1,0])),joint_step_m=float(np.linalg.norm(j[boundary]-j[boundary-1],axis=-1).mean()),boundary_acceleration=float(acc[max(0,boundary-3):boundary+3].max()),median_acceleration=float(np.median(acc)))
