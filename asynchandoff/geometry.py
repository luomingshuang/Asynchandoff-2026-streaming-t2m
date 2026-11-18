"""Differentiable HumanML3D reconstruction and derived velocities."""

import torch

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def recover263(x):
    """Differentiable official relative-root HumanML reconstruction, B,T,263."""
    zero = torch.zeros_like(x[..., :1, 0])
    a = torch.cumsum(torch.cat([zero, x[..., :-1, 0]], -1), -1)
    c = torch.cos(2 * a)
    s = torch.sin(2 * a)
    v = torch.cat([torch.zeros_like(x[..., :1, 1:3]), x[..., :-1, 1:3]], -2)
    root = torch.stack(
        [
            torch.cumsum(c * v[..., 0] - s * v[..., 1], -1),
            x[..., 3],
            torch.cumsum(s * v[..., 0] + c * v[..., 1], -1),
        ],
        -1,
    )
    local = x[..., 4:67].reshape(*x.shape[:-1], 21, 3)
    xx = (
        c[..., None] * local[..., 0] - s[..., None] * local[..., 2] + root[..., None, 0]
    )
    zz = (
        s[..., None] * local[..., 0] + c[..., None] * local[..., 2] + root[..., None, 2]
    )
    return torch.cat([root.unsqueeze(-2), torch.stack([xx, local[..., 1], zz], -1)], -2)


def complete_velocity(native, source):
    # Change derived velocities by the geometrical DELTA, preserving the source's
    # original representation at identity. One frame before the exit is editable.
    def velocity(x):
        world = recover263(x)
        angle = 2 * torch.cumsum(
            torch.cat([x.new_zeros(len(x), 1), x[:, :-1, 0]], 1), 1
        )
        d = world[:, 1:] - world[:, :-1]
        c = angle[:, :-1].cos()[:, :, None]
        s = angle[:, :-1].sin()[:, :, None]
        v = torch.stack(
            [c * d[..., 0] + s * d[..., 2], d[..., 1], -s * d[..., 0] + c * d[..., 2]],
            -1,
        ).flatten(2)
        return torch.cat([v, v.new_zeros(len(x), 1, 66)], 1)

    delta = velocity(native) - velocity(source)
    return torch.cat(
        [native[:, :, :193], source[:, :, 193:259] + delta, source[:, :, 259:]], -1
    )
