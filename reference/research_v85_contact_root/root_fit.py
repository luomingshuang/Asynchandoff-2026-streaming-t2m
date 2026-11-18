"""Weighted planar Procrustes for bridge-only outgoing root yaw/XZ velocity.

HumanML root velocity is expressed in the NEXT frame. Source target features,
RIC, root height and local rotations are never edited. This is a kinematic
candidate construction, not a contact-force or dynamics guarantee.
"""
import numpy as np
from humanml_pipeline.motion_integrity import recover_native_numpy
FEET_RIC=np.asarray([6,9,7,10])

def fit_pair(current,next_,weights,prior_yaw=0.,prior_strength=0.,optimize_yaw=True):
    """Return native half-yaw increment and NEXT-frame root displacement."""
    a,b,w=np.asarray(current,float),np.asarray(next_,float),np.asarray(weights,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or w.shape!=(len(a),)or np.any(w<0)or w.sum()<=0:
        raise ValueError('Paired XZ points and nonnegative finite weights required')
    if not all(np.isfinite(x).all()for x in [a,b,w])or not np.isfinite(prior_yaw)or not np.isfinite(prior_strength)or prior_strength<0:
        raise ValueError('Invalid finite prior/input')
    w=w/w.sum();ca=(w[:,None]*a).sum(0);cb=(w[:,None]*b).sum(0);u,v=a-ca,b-cb
    dot=float((w*(u*v).sum(-1)).sum());cross=float((w*(u[:,0]*v[:,1]-u[:,1]*v[:,0])).sum())
    scale=.5*float((w*((u*u).sum(-1)+(v*v).sum(-1))).sum())
    dot+=prior_strength*scale*np.cos(-2*prior_yaw);cross+=prior_strength*scale*np.sin(-2*prior_yaw)
    beta=np.arctan2(cross,dot)if optimize_yaw and dot*dot+cross*cross>1e-20 else -2*prior_yaw
    yaw=-.5*float(beta);c,s=np.cos(beta),np.sin(beta)
    displacement=np.array([c*ca[0]-s*ca[1],s*ca[0]+c*ca[1]])-cb
    return yaw,displacement

def reconcile(history,bridge,future,*,optimize_yaw=True,prior_strength=0.,temperature=.01):
    h,b,g=np.asarray(history),np.asarray(bridge),np.asarray(future)
    if not np.isfinite(temperature)or temperature<=0 or not all(np.isfinite(x).all()for x in [h,b,g]):
        raise ValueError('Finite features and positive temperature required')
    if h.shape!=(13,263)or b.ndim!=2 or b.shape[1]!=263 or len(b)<2 or len(g)<2 or g.shape[1]!=263:
        raise ValueError('Expected13history,>=2bridge,>=2future native263 frames')
    out=b.copy();local=np.concatenate([b[:,4:67],g[:1,4:67]]).reshape(-1,21,3)[:,FEET_RIC]
    reports=[]
    for t in range(len(b)):
        foot_y=.5*(local[t,:,1]+local[t+1,:,1]);w=np.exp(-(foot_y-foot_y.min())/temperature);w/=w.sum()
        yaw,_=fit_pair(local[t,:,[0,2]].T,local[t+1,:,[0,2]].T,w,float(b[t,0]),prior_strength,optimize_yaw)
        contact=float(np.clip((.12-foot_y.min())/.07,0.,1.));contact=contact*contact*(3-2*contact)
        new_yaw=contact*yaw+(1-contact)*float(b[t,0])
        _,vel=fit_pair(local[t,:,[0,2]].T,local[t+1,:,[0,2]].T,w,new_yaw,0.,False)
        out[t,0]=new_yaw;out[t,1:3]=contact*vel+(1-contact)*b[t,1:3]
        reports.append(dict(contact=contact,yaw_before=float(b[t,0]),yaw_after=float(out[t,0])))
    # Recompute derived channels with the exact same current-frame velocity
    # convention as the frozen boundary decoder; never alter source channels.
    full=np.concatenate([h,out,g[:2]]);j=recover_native_numpy(full);angle=np.cumsum(np.r_[0.,full[:-1,0]])[13:13+len(b)]*2
    dv=j[14:14+len(b)]-j[13:13+len(b)];c,s=np.cos(angle)[:,None],np.sin(angle)[:,None]
    v=dv.copy();v[:,:,0]=c*dv[:,:,0]+s*dv[:,:,2];v[:,:,2]=-s*dv[:,:,0]+c*dv[:,:,2]
    out[:,193:259]=v.reshape(-1,66);out[:,259:263]=(np.square(dv[:,[7,10,8,11]]).sum(-1)<.002).astype(out.dtype)
    return out,dict(mode='joint_yaw_XZ'if optimize_yaw else'XZ_only',prior_strength=prior_strength,frames=reports,source_edited=False)
