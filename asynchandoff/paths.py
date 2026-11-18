"""External asset locations; no server-specific absolute paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(kind, suffix=""):
    defaults = {
        "workspace": ROOT / "reference",
        "fd": ROOT / "external/FloodDiffusion",
        "data": ROOT / "data",
        "fd_outputs": ROOT / "checkpoints/flooddiffusion",
        "deps": ROOT / "assets/deps",
    }
    env = {
        "workspace": "ASYNCHANDOFF_WORKSPACE",
        "fd": "FLOODDIFFUSION_ROOT",
        "data": "HUMANML_DATA_ROOT",
        "fd_outputs": "FD_OUTPUTS_ROOT",
        "deps": "T2M_DEPS_ROOT",
    }
    return Path(os.environ.get(env[kind], str(defaults[kind]))).expanduser() / suffix
