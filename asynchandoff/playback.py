"""Run the actual entry + pure-history executor with a cached native target.
This example replays readiness; it does not measure fresh provider generation.
"""

import argparse, json, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .reference import activate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ready-after", type=float, default=0)
    p.add_argument("--seed", type=int, default=225700)
    from .postprocess.io import add_arguments, preflight, export_processed

    add_arguments(p)
    p.add_argument(
        "--token-length",
        type=int,
        default=40,
        help="Recorded source token count; defines the original finite horizon",
    )
    a = p.parse_args()
    preflight(a, p)
    if a.ready_after < 0:
        p.error("--ready-after must be nonnegative")
    if a.output.exists() or a.output.with_suffix(".json").exists():
        p.error("Choose a fresh output path")
    activate()
    from .infer import load_connector
    from research_v196_semantic_connector.model import bridge_factory
    from research_v16_recovery.humanml_pipeline.native_fd import NativeHumanMLFD
    from research_v180_radar128.fd_adapter import OfficialStream
    from research_v182_adaptive_handoff.scheduling import ReservationPolicy
    from research_v261_runtime_ablation import core
    from research_v300_history_return import runtime as rt

    target = np.load(a.target).astype(np.float32)
    if target.ndim != 2 or target.shape[1] != 263 or not np.isfinite(target).all():
        p.error("Target must be finite [T,263]")
    fd = NativeHumanMLFD()
    model = load_connector(a.checkpoint)
    rt.bridge = bridge_factory(model)

    def packet(actor, h, text, seed, n):
        out = []
        while len(out) < n:
            new = tuple(actor.react(tuple(h) + tuple(out), text, seed))
            if not new:
                raise RuntimeError("Empty streaming response")
            out.extend(new)
        return tuple(out[:n])

    rt.packet = lambda actor, h, text, seed, n: packet(
        actor, tuple(h[-13:]), text, seed, n
    )
    rt.fast_response = True
    rt.refill_enabled = True
    rt.repeat = 0
    rt.response_commit_policy = "official_post_compute"
    rt.retry_policy = "live_refresh"
    rt.connector_style = "learned"
    core.connector_style = "learned"
    core.exit_mode = "raw"
    rt.ablation_mode = "history_only"
    rt.reservation_policy = ReservationPolicy(adaptive=True)
    stream = OfficialStream(fd, a.seed)
    rt.initial = stream.prime()
    rt.response_stream = stream
    fd.model.text_cache.pop(a.text, None)
    actor = core.clone(fd)
    query = dict(
        index=0,
        text=a.text,
        token_length=a.token_length,
        feature_length=len(target),
        mode="finite",
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = time.monotonic()

        def ready():
            time.sleep(max(0, a.ready_after - (time.monotonic() - start)))
            return dict(
                ready_time=time.monotonic(),
                results={0: dict(success=True, features=target, text=a.text)},
            )

        arrays, stats = rt.run_stream("ours", actor, query, pool.submit(ready), start)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **arrays)
    report = dict(
        query=query,
        stats=stats,
        cached_target=True,
        readiness_replayed=True,
        checkpoint_SHA256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
    )
    sidecar = a.output.with_suffix(".json")
    sidecar.write_text(json.dumps(report, indent=2))
    try:
        postprocessing = export_processed(a.output, arrays, a)
    except Exception as error:
        report["postprocessing"] = dict(
            enabled=not a.no_postprocess,
            failed=True,
            error=str(error),
            raw_motion_retained=True,
        )
        sidecar.write_text(json.dumps(report, indent=2))
        raise
    report["postprocessing"] = postprocessing
    sidecar.write_text(json.dumps(report, indent=2))
    print(postprocessing["preferred_motion_output"])


if __name__ == "__main__":
    main()
