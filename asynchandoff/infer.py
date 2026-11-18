"""Build and screen an entry bridge; preserve the native target verbatim."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from .reference import activate
from .geometry import recover263


def load_connector(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    if "smooth_mix" in state:
        from .jerk_connector import Connector
    else:
        from .connector import Connector
    model = Connector(state["mean"], state["std"])
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def build(model, history, target, gaps=(4, 6, 8, 12, 16, 24, 32)):
    activate()
    from research_v196_semantic_connector.model import bridge_factory
    from research_v16_recovery.humanml_pipeline.native_fd import NativeHumanMLFD
    from research_v16_recovery.humanml_pipeline.contracts import Frame

    history = np.asarray(history, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if (
        history.shape != (13, 263)
        or target.ndim != 2
        or target.shape[1] != 263
        or len(target) < 3
    ):
        raise ValueError(
            "Expected history [13,263] and target [T>=3,263], unnormalized HumanML3D at 20 Hz"
        )
    if not np.isfinite(history).all() or not np.isfinite(target).all():
        raise ValueError("Inputs must be finite")
    actor = NativeHumanMLFD.__new__(NativeHumanMLFD)
    actor.np = np
    actor.recover = lambda x, n: recover263(torch.as_tensor(x)[None])[0].numpy()
    h = actor._frames(history)
    j = actor.recover(target, 22)
    goal = tuple(Frame(a, b, "immutable_target") for a, b in zip(j, target))
    attempts = []
    for gap in gaps:
        b, t, a = bridge_factory(model)(actor, h, goal, int(gap), "learned")
        attempts.append({"K": int(gap), "audit": a})
        if a["passed"]:
            bridge = np.asarray([f.native263 for f in b], np.float32)
            placed_target = np.asarray([f.native263 for f in t], np.float32)
            assert np.array_equal(placed_target, target)
            return np.concatenate([bridge, target]), {
                "accepted": True,
                "K": int(gap),
                "target_frames": len(target),
                "attempts": attempts,
            }
    return None, {"accepted": False, "target_frames": len(target), "attempts": attempts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["history", "target", "checkpoint", "output"]:
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--gaps", type=int, nargs="+", default=[4, 6, 8, 12, 16, 24, 32])
    from .postprocess.io import add_arguments, preflight, export_processed

    add_arguments(p)
    args = p.parse_args()
    preflight(args, p)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        p.error("Output already exists; use a new path")
    output, report = build(
        load_connector(args.checkpoint),
        np.load(args.history),
        np.load(args.target),
        args.gaps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    if output is None:
        raise SystemExit("No admissible bridge; rejection retained in JSON")
    with args.output.open("xb") as stream:
        np.save(stream, output)
    try:
        report["postprocessing"] = export_processed(
            args.output, {"features": output}, args
        )
    except Exception as error:
        report["postprocessing"] = dict(
            enabled=not args.no_postprocess,
            failed=True,
            error=str(error),
            raw_motion_retained=True,
        )
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
        raise
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "attempts"}, indent=2))


if __name__ == "__main__":
    main()
