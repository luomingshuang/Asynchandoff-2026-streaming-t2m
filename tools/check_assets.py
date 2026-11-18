"""Report missing assets before loading frozen models; no automatic downloads."""

import argparse, json
from pathlib import Path
from asynchandoff.paths import resolve_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scope",
        choices=["core", "training", "playback", "evaluation"],
        default="core",
    )
    a = p.parse_args()
    needed = {}
    if a.scope != "core":
        needed.update(
            fd_code=resolve_path("fd", "models/diffusion_forcing_wan.py"),
            humanml_split=resolve_path("data", "HumanML3D/test.txt"),
        )
    if a.scope in ["training", "playback"]:
        needed.update(
            fd_diffusion=resolve_path(
                "fd_outputs", "20251106_063218_ldf/step_step=50000.ckpt"
            ),
            fd_vae=resolve_path("fd_outputs", "vae_1d_z4_step=300000.ckpt"),
            text_encoder=resolve_path(
                "deps", "t5_umt5-xxl-enc-bf16/models_t5_umt5-xxl-enc-bf16.pth"
            ),
        )
    if a.scope == "training":
        needed["capture_manifest"] = resolve_path(
            "workspace", "research_v200_fd_domain/capture_manifest.json"
        )
    report = {k: {"path": str(v), "exists": v.exists()} for k, v in needed.items()}
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all(x["exists"] for x in report.values()) else 1)


if __name__ == "__main__":
    main()
