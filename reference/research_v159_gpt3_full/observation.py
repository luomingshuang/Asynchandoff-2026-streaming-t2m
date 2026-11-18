"""Retiming of native coordinate frames to the actual displayed wall-time grid."""
import numpy as np
from research_v143_teacher_framework.display import recode_actual

def observed_features(features,joints):
 x=np.asarray(features,dtype=np.float64).copy();j=np.asarray(joints,dtype=np.float64)
 if x.shape!=(len(j),263)or j.shape[1:]!=(22,3)or len(x)<4 or not np.isfinite(x).all()or not np.isfinite(j).all():raise ValueError('Invalid displayed observation')
 # World/local hip-axis difference recovers the native root frame, including
 # its original local hip articulation; this is not simply global hip heading.
 local=x[:,4:67].reshape(-1,21,3);lh=local[:,1]-local[:,0];wh=j[:,2]-j[:,1]
 valid=(np.linalg.norm(lh[:,[0,2]],axis=-1)>1e-7)&(np.linalg.norm(wh[:,[0,2]],axis=-1)>1e-7)
 theta=np.unwrap(np.arctan2(wh[:,2],wh[:,0])-np.arctan2(lh[:,2],lh[:,0]))
 if not valid.all():
  if valid.any():theta=np.interp(np.arange(len(x)),np.flatnonzero(valid),theta[valid])
  else:theta=np.zeros(len(x))
 x[:-1,0]=np.diff(theta)/2;x[-1,0]=0
 y,audit=recode_actual(x,j,np.arange(len(x)))
 audit.update(native_frame_yaw_retimed=True,degenerate_hip_axes=int((~valid).sum()),rotation6d_preserved=bool(np.array_equal(y[:,67:193],x[:,67:193])))
 return y,audit
