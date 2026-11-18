"""Experimental bridge with next-frame-coordinate stance velocity correction.
Cloned from frozen V8; only stance compensation changes. Not a learned model.
"""

import torch
from torch import nn
from .geometry import recover263, PARENTS

FEET_RIC_INDICES = (
    6,
    9,
    7,
    10,
)  # joints 7 (L_ankle), 10 (L_toe), 8 (R_ankle), 11 (R_toe) in 1..21
LOWER_BONE_INDICES = (0, 1, 3, 4, 6, 7, 9, 10)  # L/R hip, knee, ankle, toe in 0..20


def boundary_basis(history, future, gap_frames=16):
    if history.shape[1] < 2 or future.shape[1] < 2:
        raise ValueError("two observed frames required on each side")
    if history.shape[0] != future.shape[0] or history.shape[2:] != future.shape[2:]:
        raise ValueError("shape mismatch")
    t = torch.arange(1, gap_frames + 1, device=history.device, dtype=history.dtype) / (
        gap_frames + 1
    )
    t = t.reshape(1, gap_frames, *([1] * (history.ndim - 2)))
    left = history[:, -1:]
    right = future[:, :1]
    vl = (left - history[:, -2:-1]) * (gap_frames + 1)
    vr = (future[:, 1:2] - right) * (gap_frames + 1)
    base = (
        (2 * t**3 - 3 * t**2 + 1) * left
        + (t**3 - 2 * t**2 + t) * vl
        + (-2 * t**3 + 3 * t**2) * right
        + (t**3 - t**2) * vr
    )
    envelope = 16 * t.square() * (1 - t).square()
    return base, envelope


def decode_residual(history, future, residual):
    base, envelope = boundary_basis(history, future, residual.shape[1])
    return base + envelope * residual


def discrete_hermite(left2, right2, gap_frames=16):
    """Exact discrete cubic spline on integer grid k in {-2, -1, 0..G-1, G, G+1}.
    Matches P(-2)=left2[:,0], P(-1)=left2[:,1], P(G)=right2[:,0], P(G+1)=right2[:,1] to machine precision.
    """
    if (
        left2.shape[1] != 2
        or right2.shape[1] != 2
        or left2.shape[0] != right2.shape[0]
        or left2.shape[2:] != right2.shape[2:]
    ):
        raise ValueError("discrete_hermite requires (B,2,...) endpoint pairs")
    h = 1.0 / (gap_frames + 1)
    p0 = left2[:, 1:2]
    p1 = right2[:, 0:1]
    dl = (left2[:, 1:2] - left2[:, 0:1]) / h
    dr = (right2[:, 1:2] - right2[:, 0:1]) / h

    def w_fn(u):
        return 3.0 * u * u - 2.0 * u * u * u

    def psi_l(u):
        return u * (1.0 - u) * (1.0 - u)

    def psi_r(u):
        return -(1.0 - u) * u * u

    b_l = (-w_fn(-h)) / h
    b_r = (1.0 - w_fn(1.0 + h)) / h
    a11 = (-psi_l(-h)) / h
    a12 = (-psi_r(-h)) / h
    a21 = psi_l(1.0 + h) / h
    a22 = psi_r(1.0 + h) / h
    rhs0 = dl - b_l * (p1 - p0)
    rhs1 = dr - b_r * (p0 - p1)
    det = a11 * a22 - a12 * a21
    m0 = (a22 * rhs0 - a12 * rhs1) / det
    m1 = (a11 * rhs1 - a21 * rhs0) / det
    u = (
        torch.arange(1, gap_frames + 1, device=left2.device, dtype=left2.dtype) * h
    ).reshape(1, gap_frames, *([1] * (left2.ndim - 2)))
    w = w_fn(u)
    return (1.0 - w) * p0 + w * p1 + psi_l(u) * m0 + psi_r(u) * m1


def interior_envelope(
    gap_frames=16,
    *,
    hard_boundary=True,
    device=None,
    dtype=torch.float32,
    smooth_mix=0.0,
):
    """Residual modulation envelope.
    - hard_boundary=True: vanishes identically at k in {0, 1, G-2, G-1} so discrete boundary poses and
      discrete boundary first-differences are strictly invariant to any interior residual; positive on k in {2..G-3}.
    - hard_boundary=False: positive residual bell across all k in {0..G-1} for full 16-frame algebraic invertibility on TRAIN.
    """
    if hard_boundary:
        k = torch.arange(gap_frames, device=device, dtype=dtype)
        s = ((k - 1.0) / max(1, gap_frames - 3)).clamp(0.0, 1.0)
        env = 16.0 * s.square() * (1.0 - s).square()
    else:
        u = torch.arange(1, gap_frames + 1, device=device, dtype=dtype) / (
            gap_frames + 1
        )
        quartic = 16.0 * u.square() * (1.0 - u).square()
        sextic = 64.0 * u.pow(3) * (1.0 - u).pow(3)
        env = (1.0 - smooth_mix) * quartic + smooth_mix * sextic
    return env.reshape(1, gap_frames, 1)


def orthonormalize_rot6d(rot6d):
    """Differentiable twice-reorthogonalized Gram-Schmidt projection onto SO(3)^21 in 6D representation."""
    orig_shape = rot6d.shape
    r = rot6d.reshape(*orig_shape[:-1], 21, 6)
    x = r[..., :3]
    y = r[..., 3:]
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
    y = y - (x * y).sum(dim=-1, keepdim=True) * x
    y = y / torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp_min(1e-8)
    y = y - (x * y).sum(dim=-1, keepdim=True) * x
    y = y / torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([x, y], dim=-1).reshape(orig_shape)


def decompose_pose_tree(features):
    """Decompose native263 frames into root_y (...,T,1), bone vectors (...,T,21,3), unit dirs, and bone lengths."""
    root_y = features[..., 3:4]
    ric = features[..., 4:67].reshape(*features.shape[:-1], 21, 3)
    p0 = torch.cat(
        [torch.zeros_like(root_y), root_y, torch.zeros_like(root_y)], dim=-1
    ).unsqueeze(-2)
    joints_local = torch.cat([p0, ric], dim=-2)
    p_idx = PARENTS[1:]
    bones = joints_local[..., 1:, :] - joints_local[..., p_idx, :]
    lengths = torch.linalg.vector_norm(bones, dim=-1, keepdim=True).clamp_min(1e-8)
    dirs = bones / lengths
    return root_y, bones, dirs, lengths


def compose_pose_tree(root_y, bones):
    """Reconstruct RIC63 (...,T,63) by accumulating bone vectors (...,T,21,3) along PARENTS from root_y."""
    p0 = torch.cat([torch.zeros_like(root_y), root_y, torch.zeros_like(root_y)], dim=-1)
    pos = [p0]
    for c in range(1, 22):
        p = PARENTS[c]
        pos.append(pos[p] + bones[..., c - 1, :])
    return torch.stack(pos[1:], dim=-2).flatten(-2)


def support_foot_offset_y(ric):
    """Smooth support-foot vertical height/offset phi(y_feet) (..., T, 1) across the 4 foot joints."""
    feet_y = ric.reshape(*ric.shape[:-1], 21, 3)[
        ..., FEET_RIC_INDICES, 1
    ]  # (..., T, 4)
    tau = 0.005
    return -tau * torch.logsumexp(-feet_y / tau, dim=-1, keepdim=True)


def stance_consistent_root_xz(history, gap_ric, future, gap_yaw):
    """Compute stance-pinned root XZ velocity (B, G, 2) from lowest foot displacement in local root frame."""
    G = gap_ric.shape[1]
    ric_ext = torch.cat(
        [history[:, -1:, 4:67], gap_ric, future[:, :1, 4:67]], dim=1
    ).reshape(history.shape[0], G + 2, 21, 3)
    yaw_ext = torch.cat([history[:, -1:, 0], gap_yaw[..., 0]], dim=1)  # (B, G+1)
    feet_pos = ric_ext[:, :, FEET_RIC_INDICES, :]  # (B, G+2, 4, 3) for t=12..12+G+1
    p_cur = feet_pos[:, 1 : G + 1]  # t=13..12+G
    p_nxt = feet_pos[:, 2 : G + 2]  # t=14..13+G
    c = torch.cos(2.0 * yaw_ext[:, 1 : G + 1])[..., None]
    s = torch.sin(2.0 * yaw_ext[:, 1 : G + 1])[..., None]
    # Native root velocity at t is expressed in the frame at t+1:
    # root[t+1] - root[t] = R[t+1] @ v[t]. A stationary foot requires
    # v[t] = R(-delta_yaw[t]) @ foot_local[t] - foot_local[t+1].
    rot_cur_x = c * p_cur[..., 0] + s * p_cur[..., 2]
    rot_cur_z = -s * p_cur[..., 0] + c * p_cur[..., 2]
    df_x = p_nxt[..., 0] - rot_cur_x
    df_z = p_nxt[..., 2] - rot_cur_z
    foot_y = 0.5 * (p_cur[..., 1] + p_nxt[..., 1])
    weights = torch.softmax(-foot_y / 0.01, dim=-1)
    v_stance_x = -(weights * df_x).sum(dim=-1, keepdim=True)
    v_stance_z = -(weights * df_z).sum(dim=-1, keepdim=True)
    return torch.cat([v_stance_x, v_stance_z], dim=-1)


def kinematic_boundary_baselines(
    history, future, gap_frames=16, length_mode="smooth_endpoint"
):
    """Compute boundary-only baselines from observed history (B,>=13,263) and future (B,>=2,263).
    Never accesses any gap frames.
    """
    if (
        history.shape[1] < 2
        or future.shape[1] < 2
        or history.shape[-1] != 263
        or future.shape[-1] != 263
    ):
        raise ValueError(
            "history and future must have >=2 frames of 263-dim native features"
        )
    yaw_base = discrete_hermite(history[:, -2:, 0:1], future[:, :2, 0:1], gap_frames)
    vxz_hermite = discrete_hermite(history[:, -2:, 1:3], future[:, :2, 1:3], gap_frames)
    ry_h, hb, hd, hl = decompose_pose_tree(history)
    ry_f, fb, fd, fl = decompose_pose_tree(future[:, :2])
    ry_base = discrete_hermite(ry_h[:, -2:], ry_f[:, :2], gap_frames)
    sup_h = support_foot_offset_y(history[:, -2:, 4:67])
    sup_f = support_foot_offset_y(future[:, :2, 4:67])
    sup_base = discrete_hermite(sup_h, sup_f, gap_frames)
    bones_base = discrete_hermite(
        hb[:, -2:].flatten(-2), fb[:, :2].flatten(-2), gap_frames
    )
    rot6d_base = discrete_hermite(
        history[:, -2:, 67:193], future[:, :2, 67:193], gap_frames
    )
    ref_hist_len = hl[:, :13].mean(dim=1, keepdim=True)  # (B, 1, 21, 1)
    if length_mode == "history_mean":
        target_len = ref_hist_len.expand(-1, gap_frames, -1, -1)
    elif length_mode == "smooth_endpoint":
        u = (
            torch.arange(1, gap_frames + 1, device=history.device, dtype=history.dtype)
            / (gap_frames + 1)
        ).reshape(1, gap_frames, 1, 1)
        w = 3.0 * u.square() - 2.0 * (u**3)
        target_len = (1.0 - w) * hl[:, -1:] + w * fl[:, :1]
    else:
        raise ValueError(f"unknown length_mode: {length_mode}")
    return dict(
        yaw_base=yaw_base,
        vxz_hermite=vxz_hermite,
        ry_base=ry_base,
        sup_base=sup_base,
        bones_base=bones_base,
        rot6d_base=rot6d_base,
        target_len=target_len,
        ref_hist_len=ref_hist_len,
    )


def decode_kinematic_gap(
    history,
    future,
    residual=None,
    *,
    gap_frames=16,
    hard_boundary=True,
    use_stance_velocity=True,
    length_mode="smooth_endpoint",
    smooth_mix=0.0,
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
            raise ValueError(
                f"expected residual shape {(B, gap_frames, 193)}, got {tuple(residual.shape)}"
            )
    else:
        residual = torch.zeros(
            (B, gap_frames, 193), device=history.device, dtype=history.dtype
        )

    base = kinematic_boundary_baselines(
        history, future, gap_frames=gap_frames, length_mode=length_mode
    )
    env = interior_envelope(
        gap_frames=gap_frames,
        hard_boundary=hard_boundary,
        device=history.device,
        dtype=history.dtype,
        smooth_mix=smooth_mix,
    )

    yaw_pert = env * residual[..., 0:1]
    if hard_boundary:
        yaw_pert = yaw_pert - env * (
            yaw_pert.sum(dim=1, keepdim=True)
            / env.sum(dim=1, keepdim=True).clamp_min(1e-8)
        )
        mid_idx = gap_frames // 2
        yaw_pert = yaw_pert.clone()
        yaw_pert[:, mid_idx : mid_idx + 1] = yaw_pert[
            :, mid_idx : mid_idx + 1
        ] - yaw_pert.sum(dim=1, keepdim=True)
    yaw = base["yaw_base"] + yaw_pert

    bones_base_3d = base["bones_base"].reshape(B, gap_frames, 21, 3)
    res_bones_3d = residual[..., 4:67].reshape(B, gap_frames, 21, 3)
    if hard_boundary and use_stance_velocity:
        # Gate lower-body support leg & vertical support perturbations by airborne factor so stance feet stay pinned
        zero_ry = torch.zeros(
            (B, gap_frames, 1), device=history.device, dtype=history.dtype
        )
        b_norm0 = torch.linalg.vector_norm(
            bones_base_3d, dim=-1, keepdim=True
        ).clamp_min(1e-8)
        ric_base0 = compose_pose_tree(
            zero_ry, (bones_base_3d / b_norm0) * base["target_len"]
        )
        ry0 = base["sup_base"] - support_foot_offset_y(ric_base0)
        feet_y0 = (
            ry0 + ric_base0.reshape(B, gap_frames, 21, 3)[:, :, FEET_RIC_INDICES, 1]
        )
        min_foot_y0 = feet_y0.amin(dim=-1, keepdim=True)  # (B, G, 1)
        airborne_gate = torch.sigmoid((min_foot_y0 - 0.08) / 0.005)
        bone_gate = torch.ones(
            (1, 1, 21, 1), device=history.device, dtype=history.dtype
        )
        bone_gate[:, :, LOWER_BONE_INDICES, :] = 0.0
        eff_bone_gate = bone_gate + (1.0 - bone_gate) * airborne_gate.unsqueeze(-1)
        bones_raw = bones_base_3d + env.unsqueeze(-1) * eff_bone_gate * res_bones_3d
    else:
        airborne_gate = torch.ones(
            (B, gap_frames, 1), device=history.device, dtype=history.dtype
        )
        bones_raw = bones_base_3d + env.unsqueeze(-1) * res_bones_3d

    bones_norm = torch.linalg.vector_norm(bones_raw, dim=-1, keepdim=True).clamp_min(
        1e-8
    )
    dirs = bones_raw / bones_norm
    bones_fixed = dirs * base["target_len"]
    zero_ry = torch.zeros(
        (B, gap_frames, 1), device=history.device, dtype=history.dtype
    )
    ric_rel = compose_pose_tree(zero_ry, bones_fixed)
    if use_stance_velocity:
        sup_y = (
            base["sup_base"]
            + env * (airborne_gate if hard_boundary else 1.0) * residual[..., 3:4]
        )
        ry = sup_y - support_foot_offset_y(ric_rel)
    else:
        ry = base["ry_base"] + env * residual[..., 3:4]
    ric = compose_pose_tree(ry, bones_fixed)

    if use_stance_velocity:
        vxz_base = stance_consistent_root_xz(history, ric, future, yaw)
        if hard_boundary:
            vxz = vxz_base + env * airborne_gate * residual[..., 1:3]
        else:
            vxz = vxz_base + env * residual[..., 1:3]
    else:
        vxz_base = base["vxz_hermite"]
        vxz = vxz_base + env * residual[..., 1:3]

    rot6d = orthonormalize_rot6d(base["rot6d_base"] + env * residual[..., 67:193])

    prefix193 = torch.cat([yaw, vxz, ry, ric, rot6d], dim=-1)
    dummy_tail = torch.zeros(
        (B, gap_frames, 70), device=history.device, dtype=history.dtype
    )
    typed_gap = torch.cat([prefix193, dummy_tail], dim=-1)

    H = history.shape[1]
    candidate = torch.cat([history, typed_gap, future[:, :2]], dim=1)
    world_j = recover263(candidate)
    angle = torch.cumsum(
        torch.cat([torch.zeros_like(candidate[:, :1, 0]), candidate[:, :-1, 0]], dim=1),
        dim=1,
    )
    a = angle[:, H : H + gap_frames]
    cs, sn = torch.cos(2.0 * a), torch.sin(2.0 * a)
    z = torch.zeros_like(cs)
    one = torch.ones_like(cs)
    rootmat = torch.stack([cs, z, sn, z, one, z, -sn, z, cs], dim=-1).reshape(
        B, gap_frames, 3, 3
    )
    dv = world_j[:, H + 1 : H + gap_frames + 1] - world_j[:, H : H + gap_frames]
    vlocal = (rootmat[:, :, None] @ dv[..., None]).squeeze(-1).flatten(2)
    feet = (dv[:, :, [7, 10, 8, 11]].square().sum(-1) < 0.002).to(history.dtype)

    return torch.cat([prefix193, vlocal, feet], dim=-1)


def encode_kinematic_residual(
    history,
    gap_truth,
    future,
    *,
    hard_boundary=False,
    use_stance_velocity=True,
    length_mode="history_mean",
):
    """Algebraically encode a ground-truth 16-frame gap into the 193-dim kinematic residual space.
    - When hard_boundary=False, dividing by the positive envelope exactly inverts decode_kinematic_gap on all 16 frames.
    - When hard_boundary=True, encodes the exact residual on the 12 interior frames k in {2..G-3} and zeros k in {0,1,G-2,G-1}.
    """
    B, G, D = gap_truth.shape
    if D != 263:
        raise ValueError("gap_truth must have 263 channels")
    base = kinematic_boundary_baselines(
        history, future, gap_frames=G, length_mode=length_mode
    )
    env = interior_envelope(
        gap_frames=G,
        hard_boundary=hard_boundary,
        device=history.device,
        dtype=history.dtype,
    )

    ry_t, bones_t, dirs_t, _ = decompose_pose_tree(gap_truth)
    # Note: bones_base has varying norm; if we set bones_raw = dirs_t * ||bones_base|| (or directly bones_t when length matches),
    # then bones_raw / ||bones_raw|| == dirs_t exactly!
    bones_target = bones_t.flatten(-2)

    yaw_diff = gap_truth[..., 0:1] - base["yaw_base"]
    bones_diff = bones_target - base["bones_base"]
    rot6d_diff = gap_truth[..., 67:193] - base["rot6d_base"]

    if use_stance_velocity:
        zero_ry = torch.zeros((B, G, 1), device=history.device, dtype=history.dtype)
        if hard_boundary:
            mask = (env > 1e-8).to(history.dtype)
            b_rec = (base["bones_base"] + mask * bones_diff).reshape(B, G, 21, 3)
            d_rec = b_rec / torch.linalg.vector_norm(
                b_rec, dim=-1, keepdim=True
            ).clamp_min(1e-8)
            ric_rel = compose_pose_tree(zero_ry, d_rec * base["target_len"])
            ry_diff = (ry_t + support_foot_offset_y(ric_rel)) - base["sup_base"]
            ry_rec = base["sup_base"] + mask * ry_diff - support_foot_offset_y(ric_rel)
            ric_rec = compose_pose_tree(ry_rec, d_rec * base["target_len"])
            yaw_rec = base["yaw_base"] + mask * yaw_diff
        else:
            ric_rel = compose_pose_tree(zero_ry, dirs_t * base["target_len"])
            ry_diff = (ry_t + support_foot_offset_y(ric_rel)) - base["sup_base"]
            ric_rec = compose_pose_tree(ry_t, dirs_t * base["target_len"])
            yaw_rec = gap_truth[..., 0:1]
        vxz_base = stance_consistent_root_xz(history, ric_rec, future, yaw_rec)
    else:
        ry_diff = ry_t - base["ry_base"]
        vxz_base = base["vxz_hermite"]

    vxz_diff = gap_truth[..., 1:3] - vxz_base
    diff193 = torch.cat([yaw_diff, vxz_diff, ry_diff, bones_diff, rot6d_diff], dim=-1)

    if hard_boundary:
        mask = (env > 1e-8).to(history.dtype)
        safe_env = torch.where(env > 1e-8, env, torch.ones_like(env))
        return (diff193 / safe_env) * mask
    return diff193 / env


def extract_chord_free_fd_residual(fd_gap):
    """Extract boundary-drift-free interior residual from a raw FD decoded gap candidate (B, G, 263).
    Subtracts the linear chord between the entry pair mean and exit pair mean so endpoint offsets do not leak.
    """
    B, G, _ = fd_gap.shape
    ry_m, mb, _, _ = decompose_pose_tree(fd_gap)
    sup_m = support_foot_offset_y(fd_gap[..., 4:67])
    feat193 = torch.cat(
        [fd_gap[..., 0:3], sup_m, mb.flatten(-2), fd_gap[..., 67:193]], dim=-1
    )
    left_mean = 0.5 * (feat193[:, 0:1] + feat193[:, 1:2])
    right_mean = 0.5 * (feat193[:, -2:-1] + feat193[:, -1:])
    u = torch.linspace(0.0, 1.0, G, device=fd_gap.device, dtype=fd_gap.dtype).reshape(
        1, G, 1
    )
    chord = (1.0 - u) * left_mean + u * right_mean
    return feat193 - chord


class KinematicBridgeHead(nn.Module):
    """Lightweight learned residual bridge adapter operating inside decode_kinematic_gap(hard_boundary=True).
    Takes only causal history[-2:], FD decoded bridge candidate (16, 263), and future[:2].
    Never takes ground-truth gap as input. Zero-initialized output layer preserves exact baseline at step 0.
    """

    def __init__(self, width=128):
        super().__init__()
        self.enabled = True
        self.cond_proj = nn.Linear(4 * 263, width)
        self.in_proj = nn.Conv1d(193 + 2, width, kernel_size=3, padding=1)
        self.mid_proj = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.out_proj = nn.Conv1d(width, 193, kernel_size=1)
        self.fd_gate = nn.Parameter(torch.zeros(1, 1, 193))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_residual(self, history, fd_gap, future):
        if not self.enabled:
            return torch.zeros(
                (history.shape[0], fd_gap.shape[1], 193),
                device=history.device,
                dtype=history.dtype,
            )
        B, G, _ = fd_gap.shape
        fd_dev = torch.tanh(
            extract_chord_free_fd_residual(fd_gap)
        )  # (B, G, 193) bounded against OOD spikes
        u = torch.linspace(0.0, 1.0, G, device=history.device, dtype=history.dtype)
        pos = torch.stack([u, 1.0 - u], dim=0)[None].expand(B, -1, -1)  # (B, 2, G)
        cond = torch.cat(
            [history[:, -2:].flatten(1), future[:, :2].flatten(1)], dim=-1
        )  # (B, 1052)
        inp = torch.cat([fd_dev.transpose(1, 2), pos], dim=1)  # (B, 195, G)
        h = torch.nn.functional.silu(
            self.in_proj(inp) + self.cond_proj(cond)[..., None]
        )
        h = torch.nn.functional.silu(self.mid_proj(h))
        delta = torch.tanh(self.out_proj(h).transpose(1, 2)) * 0.03  # (B, G, 193)
        gate = torch.tanh(self.fd_gate) * 0.03
        return gate * fd_dev + delta

    def forward(
        self,
        history,
        fd_gap,
        future,
        *,
        use_stance_velocity=True,
        length_mode="smooth_endpoint",
    ):
        res = self.predict_residual(history, fd_gap, future)
        return decode_kinematic_gap(
            history,
            future,
            res,
            gap_frames=fd_gap.shape[1],
            hard_boundary=True,
            use_stance_velocity=use_stance_velocity,
            length_mode=length_mode,
        )
