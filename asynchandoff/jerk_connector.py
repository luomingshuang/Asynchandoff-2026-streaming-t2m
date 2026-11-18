"""Deployment-matched endpoint/contact-conditioned gap, immutable source bypass.
The observed histories and incoming source are never network outputs. One shared
network serves both boundary roles. No iterative inference or metric-encoder reward.
"""

import torch
from torch import nn
from .jerk_boundary import decode_kinematic_gap, kinematic_boundary_baselines
from .geometry import complete_velocity


class Connector(nn.Module):
    def __init__(self, mean, std, width=96):
        super().__init__()
        self.register_buffer("smooth_mix", torch.tensor(0.0))
        self.register_buffer("mean", torch.as_tensor(mean).float())
        self.register_buffer("std", torch.as_tensor(std).float().clamp_min(0.001))
        self.context = nn.Sequential(
            nn.Linear(263 * 5 + 1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.frame = nn.Linear(193 + 5, width)
        self.temporal = nn.Conv1d(width, width, 3, padding=1)
        self.out = nn.Linear(width, 68)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, s, k, return_aux=False):
        if h.shape[1] != 13 or s.shape[1] < 3:
            raise ValueError("13-frame history and >=3 incoming frames required")
        B = len(h)
        norm = lambda x: ((x - self.mean) / self.std).clamp(-10, 10)
        with torch.no_grad():
            base = decode_kinematic_gap(
                h, s, None, gap_frames=k, hard_boundary=True, use_stance_velocity=True
            )
        # Distinct endpoint velocities and source context, rather than a source-pose contraction.
        hn, sn = norm(h), norm(s)
        cond = torch.cat(
            [
                hn[:, -1],
                sn[:, 0],
                (hn[:, -1] - hn[:, -2]).clamp(-5, 5),
                (sn[:, 1] - sn[:, 0]).clamp(-5, 5),
                sn.mean(1),
                h.new_full((B, 1), k / 32),
            ],
            -1,
        )
        t = torch.arange(1, k + 1, device=h.device, dtype=h.dtype) / (k + 1)
        pos = torch.stack(
            [
                t,
                1 - t,
                t * (1 - t),
                torch.sin(torch.pi * t),
                torch.ones_like(t) * k / 32,
            ],
            -1,
        )[None].expand(B, -1, -1)
        q = torch.nn.functional.silu(
            self.frame(torch.cat([norm(base)[..., :193], pos], -1))
            + self.context(cond)[:, None]
        )
        q = torch.nn.functional.silu(
            self.temporal(q.transpose(1, 2)).transpose(1, 2) + q
        )
        coeff = torch.tanh(self.out(q))
        scales = h.new_tensor([0.015, 0.025, 0.025, 0.035] + [0.045] * 63)
        geometric = coeff[..., :67] * scales
        residual = torch.cat([geometric, h.new_zeros(B, k, 126)], -1)
        # Positive envelope inside the gap; observed endpoint pairs outside it stay exact.
        # The original first/last-two-gap freeze prevented learning seam-dominating stencils.
        mid = decode_kinematic_gap(
            h,
            s,
            residual,
            gap_frames=k,
            hard_boundary=False,
            use_stance_velocity=True,
            smooth_mix=self.smooth_mix,
        )
        # Bounded contact/root reconciliation against the same endpoint-based Hermite prior.
        # Starts exactly at the analytic stance solution, never changes source trajectory.
        prior = kinematic_boundary_baselines(h, s, gap_frames=k)["vxz_hermite"]
        env = (
            (1 - self.smooth_mix) * (16 * t.square() * (1 - t).square())
            + self.smooth_mix * (64 * t.pow(3) * (1 - t).pow(3))
        )[None, :, None]
        vxz = mid[..., 1:3] + 0.35 * env * coeff[..., 67:68] * (prior - mid[..., 1:3])
        proposal = torch.cat([mid[..., :1], vxz, mid[..., 3:]], -1)
        mid = complete_velocity(proposal, mid)
        if return_aux:
            return mid, dict(base=base, residual=residual, coeff=coeff)
        return mid
