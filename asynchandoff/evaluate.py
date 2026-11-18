"""Evaluate fixed 32-way retrieval pools or observed playback kinematics.
Use the reference worker for the full frozen evaluator and registered cohort.
"""

import argparse, json
from pathlib import Path
import numpy as np


def retrieval(text, motion, pool=32):
    text = np.asarray(text, dtype=np.float64)
    motion = np.asarray(motion, dtype=np.float64)
    if (
        text.ndim != 2
        or text.shape != motion.shape
        or not np.isfinite(text).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Finite paired [N,D] embeddings required")
    n = len(text) // pool * pool
    if n == 0:
        raise ValueError("At least one complete 32-way pool is required")
    hits = []
    matching = []
    for start in range(0, n, pool):
        t = text[start : start + pool]
        m = motion[start : start + pool]
        distance = np.sqrt(
            np.maximum(
                (t * t).sum(1)[:, None] + (m * m).sum(1)[None, :] - 2 * t @ m.T, 0
            )
        )
        # Stable tie ordering makes the policy explicit for synthetic diagnostics.
        order = np.argsort(distance, axis=1, kind="stable")
        rank = np.argmax(order == np.arange(pool)[:, None], axis=1) + 1
        hits.extend(rank)
        matching.extend(np.diag(distance))
    return {
        "N_total": len(text),
        "N_retrieval": n,
        "N_outside_complete_pools": len(text) - n,
        **{f"RTop{k}": float(np.mean(np.asarray(hits) <= k)) for k in [1, 2, 3]},
        "matching": float(np.mean(matching)),
        "direction": "text to generated motion",
        "pool_size": pool,
    }


def kinematics(joints, fps=20):
    j = np.asarray(joints, dtype=np.float64)
    if j.ndim != 3 or j.shape[1:] != (22, 3) or len(j) < 4 or not np.isfinite(j).all():
        raise ValueError("Finite [T>=4,22,3] joints required")
    jerk = np.linalg.norm(np.diff(j, n=3, axis=0) * fps**3, axis=-1)
    feet = j[:, [7, 10, 8, 11]]
    mask = (feet[:-1, :, 1] < 0.05) & (feet[1:, :, 1] < 0.05)
    speed = np.linalg.norm(np.diff(feet, axis=0)[..., [0, 2]], axis=-1) * fps
    return {
        "jerk_p95_m_s3": float(np.percentile(jerk, 95)),
        "slide_m_s": float(speed[mask].mean()) if mask.any() else None,
        "slide_valid_pairs": int(mask.sum()),
        "penetration_fraction": float((feet[:, :, 1] < -0.01).mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("retrieval")
    a.add_argument("--embeddings", type=Path, required=True)
    b = sub.add_parser("kinematics")
    b.add_argument("--joints", type=Path, required=True)
    for cmd in [a, b]:
        cmd.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists")
    if args.mode == "retrieval":
        z = np.load(args.embeddings)
        result = retrieval(z["text"], z["motion"])
    else:
        result = kinematics(np.load(args.joints))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
