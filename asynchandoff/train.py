"""Launch the released training stages without changing their loss functions."""

import argparse, runpy, os
from .reference import activate
from .paths import resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["domain", "base", "jerk-aware"])
    p.add_argument("--variant", choices=["loss_only", "c2_window"], default="loss_only")
    a = p.parse_args()
    activate()
    workspace = resolve_path("workspace")
    if a.stage == "domain":
        module = "research_v200_fd_domain.train"
        out = workspace / "research_v200_fd_domain"
    elif a.stage == "base":
        module = "research_v216_semantic_connector.train_no_attention"
        out = workspace / "research_v216_semantic_connector/semantic_no_attention"
    else:
        os.environ["VARIANT"] = a.variant
        module = "research_v248_jerk_connector.train"
        out = workspace / "research_v248_jerk_connector" / a.variant
    if any(
        (out / n).exists()
        for n in ["best.pt", "last.pt", "complete.json", "progress.json"]
    ):
        p.error(
            "Existing training outputs detected. Use a clean checkout/workspace; frozen runs are not overwritten."
        )
    out.mkdir(parents=True, exist_ok=True)
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
