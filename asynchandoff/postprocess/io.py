"""Shared command-line integration and traceable, non-overwriting exports."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import numpy as np
from .pipeline import PostprocessConfig, process_motion


def add_arguments(parser):
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Export native motion only; skip output reconstruction",
    )
    parser.add_argument(
        "--smplh-model",
        type=Path,
        default=os.getenv("ASYNCHANDOFF_SMPLH_MODEL"),
        help="Licensed neutral SMPLH_NEUTRAL.npz; enables the reviewed video mesh pipeline",
    )
    parser.add_argument(
        "--postprocess-device",
        default="cpu",
        help="Explicit fitting device (default cpu); independent of generator device",
    )
    parser.add_argument(
        "--postprocess-fit-steps",
        type=int,
        default=80,
        help="Bounded SMPL-H fit iterations per batch",
    )


def output_paths(raw_path):
    path = Path(raw_path)
    return path.with_suffix(".processed.npz"), path.with_suffix(".processed.json")


def preflight(args, parser):
    if args.no_postprocess:
        return
    if args.postprocess_fit_steps < 0:
        parser.error("--postprocess-fit-steps must be nonnegative")
    if args.smplh_model:
        if not Path(args.smplh_model).is_file():
            parser.error("SMPL-H asset does not exist; supply its licensed .npz file")
        if importlib.util.find_spec("smplx") is None:
            parser.error("SMPL-H reconstruction requires: pip install -e '.[mesh]'")
    for path in output_paths(args.output):
        if path.exists():
            parser.error(f"Processed output exists: {path}; choose a new output path")


def export_processed(raw_path, arrays, args):
    if args.no_postprocess:
        return dict(enabled=False, preferred_motion_output=str(raw_path))
    config = PostprocessConfig(
        smplh_model=str(args.smplh_model) if args.smplh_model else None,
        device=args.postprocess_device,
        fit_steps=args.postprocess_fit_steps,
    )
    path, sidecar = output_paths(raw_path)
    if path.exists() or sidecar.exists():
        raise FileExistsError(
            "Processed outputs already exist; choose a new output path"
        )
    joints = arrays.get("joints")
    if joints is None:
        import torch
        from ..geometry import recover263

        features = np.asarray(arrays["features"])
        joints = recover263(torch.as_tensor(features)[None])[0].cpu().numpy()
    clock = arrays.get("clock", arrays.get("wall_grid_s"))
    start = time.perf_counter()
    data, report = process_motion(joints, config, clock)
    for key in ["source_ownership", "kind", "command", "display_times"]:
        if key in arrays and len(arrays[key]) == len(joints):
            data[key] = np.asarray(arrays[key]).copy()
    report.update(
        raw_motion=str(raw_path),
        raw_sha256=hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
        processing_seconds=time.perf_counter() - start,
        latency_scope="Post-export processing; excluded from recorded model/player timings",
    )
    report["implementation_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    if config.smplh_model:
        report["smplh_asset_sha256"] = hashlib.sha256(
            Path(config.smplh_model).read_bytes()
        ).hexdigest()
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
    sidecar.write_text(json.dumps(report, indent=2))
    return dict(
        enabled=True,
        profile=report["profile"],
        preferred_motion_output=str(path),
        processing_report=str(sidecar),
        raw_motion=str(raw_path),
    )
