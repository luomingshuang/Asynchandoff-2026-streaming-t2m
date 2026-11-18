"""Independent native-content and planar-placement validation, without model imports."""
import numpy as np

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def recover_native_numpy(features):
    x = np.asarray(features, dtype=np.float64)
    angle = np.cumsum(np.r_[0., x[:-1, 0]])
    c, s = np.cos(2 * angle), np.sin(2 * angle)
    v = np.concatenate([np.zeros((1, 2)), x[:-1, 1:3]], axis=0)
    root = np.stack([np.cumsum(c * v[:, 0] - s * v[:, 1]), x[:, 3],
                     np.cumsum(s * v[:, 0] + c * v[:, 1])], axis=-1)
    local = x[:, 4:67].reshape(-1, 21, 3)
    joints = local.copy()
    joints[..., 0] = c[:, None] * local[..., 0] - s[:, None] * local[..., 2] + root[:, None, 0]
    joints[..., 2] = s[:, None] * local[..., 0] + c[:, None] * local[..., 2] + root[:, None, 2]
    return np.concatenate([root[:, None], joints], axis=1)


def planar_placement(source_joints, placed_joints):
    a, b = np.asarray(source_joints, dtype=np.float64), np.asarray(placed_joints, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3 or len(a) == 0:
        raise ValueError('nonempty, equal-sized joint sequences required')
    va, vb = a[0, 2] - a[0, 1], b[0, 2] - b[0, 1]
    yaw = np.arctan2(vb[2], vb[0]) - np.arctan2(va[2], va[0])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
    delta = b[0, 0] - a[0, 0] @ rot.T
    offset = delta.copy()
    offset[1] = 0.
    return dict(yaw=float(yaw), XZ_offset=offset.tolist(), implied_Y_offset=float(delta[1]),
                world_SE2_max_error=float(np.max(np.abs(a @ rot.T + offset - b))))


def verify_target_content(source_frames, placed_frames, tolerance=2e-5):
    source, placed = tuple(source_frames), tuple(placed_frames)
    checks = dict(target_length_exact=len(source) == len(placed) and len(source) > 0,
                  target_native_exact=False, target_SE2_only=False)
    result = dict(checks=checks, passed=False, placement=None)
    if not checks['target_length_exact']:
        return result
    if any(f.native263 is None for f in source + placed):
        return result
    checks['target_native_exact'] = bool(np.array_equal(
        np.asarray([f.native263 for f in source]), np.asarray([f.native263 for f in placed])))
    placement = planar_placement([f.joints for f in source], [f.joints for f in placed])
    checks['target_SE2_only'] = bool(placement['world_SE2_max_error'] <= tolerance
                                    and abs(placement['implied_Y_offset']) <= tolerance)
    result.update(passed=all(checks.values()), placement=placement)
    return result


def verify_native_joints(frames, tolerance=2e-5):
    frames = tuple(frames)
    if not frames or any(f.native263 is None for f in frames):
        return False
    rebuilt = recover_native_numpy([f.native263 for f in frames])
    actual = np.asarray([f.joints for f in frames])
    audit = planar_placement(rebuilt, actual)
    return bool(audit['world_SE2_max_error'] <= tolerance and abs(audit['implied_Y_offset']) <= tolerance)
