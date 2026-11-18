"""All-trial actual-joint display observation, preserving original yaw/rotation fields.
New observation protocol; never repairs frozen raw data or claims FK consistency.
"""
import numpy as np
from research_v16_recovery.humanml_pipeline.motion_integrity import recover_native_numpy,planar_placement

def recode_actual(features,joints,indices):
 x=np.asarray(features,dtype=np.float64);world=np.asarray(joints,dtype=np.float64);idx=np.asarray(indices)
 if x.shape!=(len(world),263)or world.shape[1:]!=(22,3)or len(idx)<2 or np.any(np.diff(idx)<0)or not np.isfinite(world).all():raise ValueError('Invalid recording')
 placement=planar_placement(recover_native_numpy(x),world);theta=(2*np.cumsum(np.r_[0.,x[:-1,0]])+placement['yaw'])[idx];j=world[idx];out=x[idx].copy();out[:,:3]=0;out[:,193:]=0;out[:,3]=j[:,0,1]
 local=j[:,1:].copy();local[...,0]-=j[:,None,0,0];local[...,2]-=j[:,None,0,2];c=np.cos(theta)[:,None];s=np.sin(theta)[:,None];local[...,0],local[...,2]=(c*local[...,0]+s*local[...,2]).copy(),(-s*local[...,0]+c*local[...,2]).copy();out[:,4:67]=local.reshape(-1,63)
 out[:-1,0]=np.diff(theta)/2;delta=np.diff(j[:,0][:,[0,2]],axis=0);c=np.cos(theta[1:]);s=np.sin(theta[1:]);out[:-1,1]=c*delta[:,0]+s*delta[:,1];out[:-1,2]=-s*delta[:,0]+c*delta[:,1]
 dv=np.diff(j,axis=0);c=np.cos(theta[:-1])[:,None];s=np.sin(theta[:-1])[:,None];v=dv.copy();v[...,0]=c*dv[...,0]+s*dv[...,2];v[...,2]=-s*dv[...,0]+c*dv[...,2];out[:-1,193:259]=v.reshape(-1,66)
 feet=j[:,[7,10,8,11]];speed=20*np.linalg.norm(np.diff(feet,axis=0)[...,[0,2]],axis=-1);out[:-1,259:]=((feet[:-1,:,1]<.05)&(feet[1:,:,1]<.05)&(speed<.2));out[-1,259:]=feet[-1,:,1]<.05
 c,s=np.cos(theta[0]),np.sin(theta[0]);rot=np.array([[c,0,-s],[0,1,0],[s,0,c]]);offset=j[0,0].copy();offset[1]=0;err=float(np.max(np.abs(recover_native_numpy(out)@rot.T+offset-j)));assert err<=2e-5,err
 return out,dict(actual_joint_reconstruction_max_error=err,original_native_world_error=placement['world_SE2_max_error'],changed_observation_protocol=True,not_FK_consistency_claim=True)
