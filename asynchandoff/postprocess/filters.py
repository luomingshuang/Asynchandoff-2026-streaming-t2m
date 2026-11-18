"""Short-clip-safe temporal filters. Positions in metres; rotations on SO(3)."""

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def smooth_positions(values, window=7):
    values = np.asarray(values, dtype=np.float64)
    size = min(window, len(values) if len(values) % 2 else len(values) - 1)
    if size < 3:
        return values.copy()
    return savgol_filter(values, size, min(2, size - 1), axis=0, mode="interp")


def smooth_rotations(rotations, passes=2):
    """Average relative rotation vectors, avoiding Euler/quaternion wrap jumps."""
    result = np.asarray(rotations, dtype=np.float64).copy()
    count = len(result)
    weights = [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05]
    for _ in range(passes):
        old = result.copy()
        for joint in range(result.shape[1]):
            rotation = Rotation.from_matrix(old[:, joint])
            delta = np.zeros((count, 3))
            for offset, weight in zip(range(-3, 4), weights):
                index = np.clip(np.arange(count) + offset, 0, count - 1)
                delta += weight * (rotation.inv() * rotation[index]).as_rotvec()
            result[:, joint] = (rotation * Rotation.from_rotvec(delta)).as_matrix()
    return result
