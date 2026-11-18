"""Independent analytic candidates; source target and frozen gate unchanged.
Length profile, bounded support interpolation, and endpoint root-velocity matching.
Not a learned decoder. Default parameters reproduce the frozen construction.
"""
import torch
from research_v16_recovery.humanml_pipeline.native_boundary_basis import (
 kinematic_boundary_baselines, interior_envelope, decompose_pose_tree,
 support_foot_offset_y, compose_pose_tree, stance_consistent_root_xz,
 LOWER_BONE_INDICES, FEET_RIC_INDICES, orthonormalize_rot6d, recover263, discrete_hermite)
def decode_candidate(
    history,
    future,
    residual=None,
    *,
    gap_frames=16,
    hard_boundary=True,
    use_stance_velocity=True,
    length_mode='smooth_endpoint',
    length_power=1., support_mode='original', endpoint_velocity=False, support_floor=None, stance_temperature=.01, jet_blend=False, joint_floor=None,
):
    """Decode complete 263-dim gap (B, G, 263) from history, future, and optional 193-dim kinematic residual.
    Residual layout (193 channels):
      [0:1]     yaw_vel residual (1)
      [1:3]     root_xz_vel residual (2)
      [3:4]     root_y residual (1)
      [4:67]    bone vector residual before direction projection (63)
      [67:193]  rot6d residual before Gram-Schmidt projection (126)
    Channels [193:259] (local_vel) and [259:263] (foot_contact) are deterministically and differentiably
    reconstructed from the resulting kinematic trajectory with positional consistency; full rotational FK consistency is not guaranteed.
    """
    B = history.shape[0]
    if residual is not None:
        gap_frames = residual.shape[1]
        if residual.shape != (B, gap_frames, 193):
            raise ValueError(f'expected residual shape {(B, gap_frames, 193)}, got {tuple(residual.shape)}')
    else:
        residual = torch.zeros((B, gap_frames, 193), device=history.device, dtype=history.dtype)

    base = kinematic_boundary_baselines(history, future, gap_frames=gap_frames, length_mode=length_mode)
    if length_power != 1.:
        _, _, _, hl = decompose_pose_tree(history)
        _, _, _, fl = decompose_pose_tree(future[:, :2])
        u = (torch.arange(1,gap_frames+1,device=history.device,dtype=history.dtype)/(gap_frames+1)).reshape(1,gap_frames,1,1)
        w = (3*u.square()-2*u.pow(3)).pow(length_power)
        base['target_len'] = (1-w)*hl[:,-1:] + w*fl[:,:1]
    if support_mode == 'bounded':
        left = support_foot_offset_y(history[:,-1:,4:67])
        right = support_foot_offset_y(future[:,:1,4:67])
        u = (torch.arange(1,gap_frames+1,device=history.device,dtype=history.dtype)/(gap_frames+1)).reshape(1,gap_frames,1)
        w = 3*u.square()-2*u.pow(3)
        base['sup_base'] = (1-w)*left + w*right
    elif support_mode != 'original':
        raise ValueError('unknown support interpolation')
    if support_floor is not None:
        base['sup_base'] = base['sup_base'].clamp_min(support_floor)
    env = interior_envelope(gap_frames=gap_frames, hard_boundary=hard_boundary, device=history.device, dtype=history.dtype)

    yaw_pert = env * residual[..., 0:1]
    if hard_boundary:
        yaw_pert = yaw_pert - env * (yaw_pert.sum(dim=1, keepdim=True) / env.sum(dim=1, keepdim=True).clamp_min(1e-8))
        mid_idx = gap_frames // 2
        yaw_pert = yaw_pert.clone()
        yaw_pert[:, mid_idx : mid_idx + 1] = yaw_pert[:, mid_idx : mid_idx + 1] - yaw_pert.sum(dim=1, keepdim=True)
    yaw = base['yaw_base'] + yaw_pert

    bones_base_3d = base['bones_base'].reshape(B, gap_frames, 21, 3)
    res_bones_3d = residual[..., 4:67].reshape(B, gap_frames, 21, 3)
    if hard_boundary and use_stance_velocity:
        # Gate lower-body support leg & vertical support perturbations by airborne factor so stance feet stay pinned
        zero_ry = torch.zeros((B, gap_frames, 1), device=history.device, dtype=history.dtype)
        b_norm0 = torch.linalg.vector_norm(bones_base_3d, dim=-1, keepdim=True).clamp_min(1e-8)
        ric_base0 = compose_pose_tree(zero_ry, (bones_base_3d / b_norm0) * base['target_len'])
        ry0 = base['sup_base'] - support_foot_offset_y(ric_base0)
        feet_y0 = ry0 + ric_base0.reshape(B, gap_frames, 21, 3)[:, :, FEET_RIC_INDICES, 1]
        min_foot_y0 = feet_y0.amin(dim=-1, keepdim=True)  # (B, G, 1)
        airborne_gate = torch.sigmoid((min_foot_y0 - 0.08) / 0.005)
        bone_gate = torch.ones((1, 1, 21, 1), device=history.device, dtype=history.dtype)
        bone_gate[:, :, LOWER_BONE_INDICES, :] = 0.0
        eff_bone_gate = bone_gate + (1.0 - bone_gate) * airborne_gate.unsqueeze(-1)
        bones_raw = bones_base_3d + env.unsqueeze(-1) * eff_bone_gate * res_bones_3d
    else:
        airborne_gate = torch.ones((B, gap_frames, 1), device=history.device, dtype=history.dtype)
        bones_raw = bones_base_3d + env.unsqueeze(-1) * res_bones_3d

    bones_norm = torch.linalg.vector_norm(bones_raw, dim=-1, keepdim=True).clamp_min(1e-8)
    dirs = bones_raw / bones_norm
    bones_fixed = dirs * base['target_len']
    zero_ry = torch.zeros((B, gap_frames, 1), device=history.device, dtype=history.dtype)
    ric_rel = compose_pose_tree(zero_ry, bones_fixed)
    if use_stance_velocity:
        sup_y = base['sup_base'] + env * (airborne_gate if hard_boundary else 1.0) * residual[..., 3:4]
        ry = sup_y - support_foot_offset_y(ric_rel)
    else:
        ry = base['ry_base'] + env * residual[..., 3:4]
    ric = compose_pose_tree(ry, bones_fixed)

    if use_stance_velocity:
        vxz_base = stance_velocity(history, ric, future, yaw, stance_temperature)
        if endpoint_velocity:
            vxz_base = env*vxz_base + (1-env)*base['vxz_hermite']
        if hard_boundary:
            vxz = vxz_base + env * airborne_gate * residual[..., 1:3]
        else:
            vxz = vxz_base + env * residual[..., 1:3]
    else:
        vxz_base = base['vxz_hermite']
        vxz = vxz_base + env * residual[..., 1:3]

    rot6d = orthonormalize_rot6d(base['rot6d_base'] + env * residual[..., 67:193])

    prefix193 = torch.cat([yaw, vxz, ry, ric, rot6d], dim=-1)
    if jet_blend:
        direct = discrete_hermite(history[:,-2:,:193],future[:,:2,:193],gap_frames)
        prefix193 = (1-env)*direct + env*prefix193
        prefix193 = torch.cat([prefix193[...,:67],orthonormalize_rot6d(prefix193[...,67:193])],-1)
    if joint_floor is not None:
        ricj=prefix193[...,4:67].reshape(B,gap_frames,21,3)
        lift=(joint_floor-ricj[...,FEET_RIC_INDICES,1].amin(-1)).clamp_min(0)
        delta=torch.stack([torch.zeros_like(lift),lift,torch.zeros_like(lift)],-1)
        ricj=ricj+delta[...,None,:]
        prefix193=torch.cat([prefix193[...,:3],prefix193[...,3:4]+lift[...,None],ricj.flatten(-2),prefix193[...,67:193]],-1)
    dummy_tail = torch.zeros((B, gap_frames, 70), device=history.device, dtype=history.dtype)
    typed_gap = torch.cat([prefix193, dummy_tail], dim=-1)

    H = history.shape[1]
    candidate = torch.cat([history, typed_gap, future[:, :2]], dim=1)
    world_j = recover263(candidate)
    angle = torch.cumsum(torch.cat([torch.zeros_like(candidate[:, :1, 0]), candidate[:, :-1, 0]], dim=1), dim=1)
    a = angle[:, H : H + gap_frames]
    cs, sn = torch.cos(2.0 * a), torch.sin(2.0 * a)
    z = torch.zeros_like(cs)
    one = torch.ones_like(cs)
    rootmat = torch.stack([cs, z, sn, z, one, z, -sn, z, cs], dim=-1).reshape(B, gap_frames, 3, 3)
    dv = world_j[:, H + 1 : H + gap_frames + 1] - world_j[:, H : H + gap_frames]
    vlocal = (rootmat[:, :, None] @ dv[..., None]).squeeze(-1).flatten(2)
    feet = (dv[:, :, [7, 10, 8, 11]].square().sum(-1) < 0.002).to(history.dtype)

    return torch.cat([prefix193, vlocal, feet], dim=-1)



def stance_velocity(history,ric,future,yaw,temperature):
    if temperature == .01:return stance_consistent_root_xz(history,ric,future,yaw)
    G=ric.shape[1];ext=torch.cat([history[:,-1:,4:67],ric,future[:,:1,4:67]],1).reshape(history.shape[0],G+2,21,3)
    feet=ext[:,:,FEET_RIC_INDICES,:];cur=feet[:,1:G+1];nxt=feet[:,2:G+2]
    c=torch.cos(2*yaw[...,0])[...,None];s=torch.sin(2*yaw[...,0])[...,None]
    dx=nxt[...,0]-(c*cur[...,0]+s*cur[...,2]);dz=nxt[...,2]-(-s*cur[...,0]+c*cur[...,2])
    weights=torch.softmax(-.5*(cur[...,1]+nxt[...,1])/temperature,dim=-1)
    return torch.stack([-(weights*dx).sum(-1),-(weights*dz).sum(-1)],-1)
