"""Output-only motion reconstruction; never edits native features or model history.

The SMPL-H path ports the reviewed V6 video pipeline: bounded limb fit, SO(3)
filtering, anatomical bounds, source-ankle leg IK, and floor clearance.
Without licensed SMPL-H assets, the same skeletal stages export a 22-joint rig.
"""

from dataclasses import asdict, dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .filters import smooth_positions, smooth_rotations
from .kinematics import PARENTS, basis, frame, unit, hinge_angle, poses_from_joints


@dataclass(frozen=True)
class PostprocessConfig:
    fps: float = 20.0
    smplh_model: str | None = None
    device: str = "cpu"
    fit_steps: int = 80
    batch_size: int = 64


class SkeletonRig:
    """Fixed bone lengths estimated from this clip; HumanML3D T-pose axes."""

    def __init__(self, source):
        offsets = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, -1, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, -1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 1],
                [0, 1, 0],
                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [1, 0, 0],
                [-1, 0, 0],
                [1, 0, 0],
                [-1, 0, 0],
                [1, 0, 0],
                [-1, 0, 0],
            ],
            dtype=float,
        )
        self.rest = np.zeros((22, 3))
        for q in range(1, 22):
            length = np.median(
                np.linalg.norm(source[:, q] - source[:, PARENTS[q]], axis=-1)
            )
            if length < 1e-5:
                raise ValueError(f"Degenerate source bone at joint {q}")
            self.rest[q] = self.rest[PARENTS[q]] + offsets[q] * length
        self.faces = None
        self.foot_masks = [np.array([7, 10]), np.array([8, 11])]

    def skin(self, rotations, root):
        joints = np.zeros((len(rotations), 22, 3))
        joints[:, 0] = root
        global_rot = np.empty_like(rotations)
        for q in range(22):
            parent = PARENTS[q]
            global_rot[:, q] = (
                rotations[:, q] if q == 0 else global_rot[:, parent] @ rotations[:, q]
            )
            if q:
                joints[:, q] = joints[:, parent] + np.einsum(
                    "tij,j->ti", global_rot[:, parent], self.rest[q] - self.rest[parent]
                )
        return joints.copy(), joints


class SMPLHRig:
    def __init__(self, config):
        import torch
        import smplx

        self.torch = torch
        self.config = config
        self.model = (
            smplx.SMPLH(
                config.smplh_model,
                ext="npz",
                gender="neutral",
                use_pca=False,
                flat_hand_mean=True,
                batch_size=config.batch_size,
            )
            .to(config.device)
            .eval()
            .requires_grad_(False)
        )
        m = self.model
        with torch.no_grad():
            self.rest = (
                m(
                    body_pose=torch.zeros(1, 63, device=config.device),
                    global_orient=torch.zeros(1, 3, device=config.device),
                    betas=torch.zeros(1, 10, device=config.device),
                    left_hand_pose=torch.zeros(1, 45, device=config.device),
                    right_hand_pose=torch.zeros(1, 45, device=config.device),
                )
                .joints[0, :22]
                .cpu()
                .numpy()
            )
        self.faces = m.faces
        weights = m.lbs_weights.detach().cpu().numpy()
        self.foot_masks = [
            np.flatnonzero(weights[:, [7, 10]].sum(1) > 0.2),
            np.flatnonzero(weights[:, [8, 11]].sum(1) > 0.2),
        ]

    def tensor_skin(self, body):
        from smplx.lbs import lbs

        torch = self.torch
        m = self.model
        n = len(body)
        hands = torch.eye(3, device=body.device).reshape(1, 1, 3, 3).expand(n, 30, 3, 3)
        return lbs(
            torch.zeros(n, 10, device=body.device),
            torch.cat([body, hands], 1),
            m.v_template,
            m.shapedirs,
            m.posedirs,
            m.J_regressor,
            m.parents,
            m.lbs_weights,
            pose2rot=False,
        )

    def skin(self, rotations, root):
        torch = self.torch
        vertices = []
        joints = []
        with torch.no_grad():
            for start in range(0, len(root), self.config.batch_size):
                body = torch.as_tensor(
                    rotations[start : start + self.config.batch_size],
                    dtype=torch.float32,
                    device=self.config.device,
                )
                v, j = self.tensor_skin(body)
                shift = (
                    torch.as_tensor(
                        root[start : start + len(body), None],
                        dtype=torch.float32,
                        device=self.config.device,
                    )
                    - j[:, :1]
                )
                vertices.append((v + shift).cpu().numpy())
                joints.append((j[:, :22] + shift).cpu().numpy())
        return np.concatenate(vertices), np.concatenate(joints)

    def fit(self, local, global_ref, source):
        """Reviewed bounded 0.12-rad limb fit; torso and distal frames anchored."""
        torch = self.torch
        from smplx.lbs import batch_rodrigues

        trainable = [1, 2, 4, 5, 16, 17, 18, 19]
        lookup = {q: k for k, q in enumerate(trainable)}
        result = []
        for first in range(0, len(source), self.config.batch_size):
            target = torch.as_tensor(
                source[first : first + self.config.batch_size],
                dtype=torch.float32,
                device=self.config.device,
            )
            reference = torch.as_tensor(
                local[first : first + len(target)],
                dtype=torch.float32,
                device=self.config.device,
            )
            delta = torch.nn.Parameter(
                torch.zeros(len(target), 8, 3, device=self.config.device)
            )
            optimizer = torch.optim.Adam([delta], lr=0.035)

            def pose():
                rotations = []
                globals_ = []
                for q in range(22):
                    r = reference[:, q]
                    if q in lookup:
                        r = r @ batch_rodrigues(
                            0.12 * torch.tanh(delta[:, lookup[q]])
                        ).reshape(-1, 3, 3)
                    if q in [7, 8]:
                        desired = torch.as_tensor(
                            global_ref[first : first + len(target), q],
                            dtype=torch.float32,
                            device=self.config.device,
                        )
                        r = globals_[PARENTS[q]].transpose(1, 2) @ desired
                    rotations.append(r)
                    globals_.append(r if q == 0 else globals_[PARENTS[q]] @ r)
                return torch.stack(rotations, 1)

            with torch.enable_grad():
                for _ in range(self.config.fit_steps):
                    optimizer.zero_grad()
                    body = pose()
                    _, j = self.tensor_skin(body)
                    loss = (
                        (j[:, :22] + target[:, :1] - j[:, :1] - target) ** 2
                    ).mean() + 0.002 * (0.12 * torch.tanh(delta)).square().mean()
                    loss.backward()
                    optimizer.step()
            result.append(pose().detach().cpu().numpy())
        return np.concatenate(result)


def anatomical_bounds(rotations):
    rot = rotations.copy()
    limits = {
        12: ([-0.75, -0.35, -0.5], [0.75, 0.35, 0.5]),
        7: ([-0.9, -0.35, -0.45], [0.9, 0.35, 0.45]),
        8: ([-0.9, -0.35, -0.45], [0.9, 0.35, 0.45]),
        4: ([0, -0.08, -0.08], [2.65, 0.08, 0.08]),
        5: ([0, -0.08, -0.08], [2.65, 0.08, 0.08]),
        18: ([-0.1, -2.65, -0.1], [0.1, 0, 0.1]),
        19: ([-0.1, 0, -0.1], [0.1, 2.65, 0.1]),
        1: ([-2, -1, -1.1], [2, 1, 1.1]),
        2: ([-2, -1, -1.1], [2, 1, 1.1]),
    }
    for q, (lo, hi) in limits.items():
        a = np.clip(Rotation.from_matrix(rot[:, q]).as_rotvec(), lo, hi)
        cap = 0.85 if q == 12 else 1.05
        if q in [7, 8, 12]:
            a *= np.minimum(1, cap / np.maximum(np.linalg.norm(a, axis=-1), 1e-9))[
                :, None
            ]
        a = np.clip(smooth_positions(a, 5), lo, hi)
        if q in [7, 8, 12]:
            a *= np.minimum(1, cap / np.maximum(np.linalg.norm(a, axis=-1), 1e-9))[
                :, None
            ]
        rot[:, q] = Rotation.from_rotvec(a).as_matrix()
    for q in [10, 11, 15, 20, 21]:
        rot[:, q] = np.eye(3)
    return rot


def contact_ik(rig, rotations, source):
    """Two-link source-ankle solve with pelvis knee poles and rigid skinning."""
    rot = rotations.copy()
    smooth = smooth_positions(source)
    root = smooth[:, 0]
    rest = rig.rest
    count = len(source)
    vertices, joints = rig.skin(rot, root)
    lift = np.zeros((count, 2))
    for iteration in range(4):
        global_rot = np.empty_like(rot)
        for q in range(22):
            global_rot[:, q] = (
                rot[:, q] if q == 0 else global_rot[:, PARENTS[q]] @ rot[:, q]
            )
        for leg, (hip, knee, ankle) in enumerate([(1, 4, 7), (2, 5, 8)]):
            if iteration:
                lift[:, leg] += np.maximum(
                    0, 0.006 - vertices[:, rig.foot_masks[leg], 1].min(1)
                )
            a0 = rest[knee] - rest[hip]
            b0 = rest[ankle] - rest[knee]
            l1 = np.linalg.norm(a0)
            l2 = np.linalg.norm(b0)
            for t in range(count):
                h = joints[t, hip]
                goal = smooth[t, ankle].copy()
                goal[1] += lift[t, leg]
                direction = unit(goal - h)
                distance = np.clip(
                    np.linalg.norm(goal - h), abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5
                )
                goal = h + distance * direction
                axis = global_rot[t, 0, :, 0]
                axis = unit(axis - direction * np.dot(axis, direction))
                pole = unit(np.cross(direction, axis))
                cosine = np.clip(
                    (l1 * l1 + distance * distance - l2 * l2) / (2 * l1 * distance),
                    -1,
                    1,
                )
                k = (
                    h
                    + direction * l1 * cosine
                    + pole * l1 * np.sqrt(1 - cosine * cosine)
                )
                bend_axis = unit(np.cross(k - h, goal - k), axis)
                if np.dot(bend_axis, axis) < 0:
                    bend_axis = -bend_axis
                rh = basis(k - h, bend_axis) @ basis(a0, np.array([1.0, 0, 0])).T
                angle = np.clip(
                    hinge_angle(b0, rh.T @ (goal - k), np.array([1.0, 0, 0])), 0, 2.65
                )
                rk = rh @ Rotation.from_rotvec([angle, 0, 0]).as_matrix()
                rot[t, hip] = global_rot[t, PARENTS[hip]].T @ rh
                rot[t, knee] = Rotation.from_rotvec([angle, 0, 0]).as_matrix()
                foot = frame(np.array([0.0, 1, 0]), global_rot[t, 0, :, 0])
                a = np.clip(
                    Rotation.from_matrix(rk.T @ foot).as_rotvec(),
                    [-0.9, -0.35, -0.45],
                    [0.9, 0.35, 0.45],
                )
                a *= min(1, 1.05 / max(np.linalg.norm(a), 1e-9))
                rot[t, ankle] = Rotation.from_rotvec(a).as_matrix()
        vertices, joints = rig.skin(rot, root)
    residual = np.maximum(0, 0.002 - vertices[:, :, 1].min(1))
    vertices[:, :, 1] += residual[:, None]
    joints[:, :, 1] += residual[:, None]
    return vertices, joints, rot, residual


def process_motion(joints, config=None, timestamps=None):
    config = config or PostprocessConfig()
    source = np.asarray(joints, dtype=np.float64)
    if (
        source.ndim != 3
        or source.shape[1:] != (22, 3)
        or not len(source)
        or not np.isfinite(source).all()
    ):
        raise ValueError("Expected finite nonempty [T,22,3] joints, Y-up, metres")
    if (
        not np.isfinite(config.fps)
        or config.fps <= 0
        or config.batch_size < 1
        or config.fit_steps < 0
    ):
        raise ValueError("Invalid fps, batch size or fitting iterations")
    clock = (
        np.arange(len(source)) / config.fps
        if timestamps is None
        else np.asarray(timestamps, dtype=float)
    )
    if (
        clock.shape != (len(source),)
        or not np.isfinite(clock).all()
        or np.any(np.diff(clock) < 0)
    ):
        raise ValueError(
            "Timestamps must be finite, nondecreasing and match frame count"
        )
    rig = SMPLHRig(config) if config.smplh_model else SkeletonRig(source)
    local, global_ref = poses_from_joints(source, rig.rest)
    if isinstance(rig, SMPLHRig):
        local = rig.fit(local, global_ref, source)
    local = anatomical_bounds(smooth_rotations(local))
    vertices, processed, rotations, clearance = contact_ik(rig, local, source)
    errors = np.linalg.norm(processed - source, axis=-1)
    data = dict(
        joints=processed.astype(np.float32),
        rotations=rotations.astype(np.float32),
        clock=clock.copy(),
        root_clearance=clearance.astype(np.float32),
    )
    if rig.faces is not None:
        data.update(vertices=vertices.astype(np.float32), faces=rig.faces)
    report = dict(
        profile="reviewed-v6-smplh" if config.smplh_model else "skeletal-22",
        configuration=asdict(config),
        frames=len(source),
        native_features_modified=False,
        stages=[
            "position_filter",
            "twist_resolved_ik",
            "bounded_limb_fit" if config.smplh_model else "fixed_length_skeletal_fk",
            "so3_filter",
            "anatomical_bounds",
            "two_link_leg_ik",
            "floor_clearance",
        ],
        neutral_head_wrists_fingers=True,
        neck_cone_rad=0.85,
        ankle_cone_rad=1.05,
        mean_joint_fit_error_m=float(errors.mean()),
        p95_joint_fit_error_m=float(np.percentile(errors, 95)),
        max_root_clearance_m=float(clearance.max()),
        scope="Output-only reconstruction; raw features, history and timestamps unchanged. Offline symmetric smoothing; not a physical guarantee or a real-time benchmark.",
    )
    return data, report
