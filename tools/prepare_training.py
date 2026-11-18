"""Prepare source/capture manifests and normalization without running models."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from asynchandoff.paths import resolve_path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("sources")
    s.add_argument("--records", type=Path, required=True)
    n = sub.add_parser("normalization")
    n.add_argument("--mean", type=Path, required=True)
    n.add_argument("--std", type=Path, required=True)
    sub.add_parser("merge-captures")
    a = p.parse_args()
    root = resolve_path("workspace")
    if a.stage == "normalization":
        mean, std = np.load(a.mean), np.load(a.std)
        if (
            mean.shape != (263,)
            or std.shape != (263,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
        ):
            p.error("Expected finite [263] normalization arrays")
        dest = root / "research_v158_source_residual/v4/best.pt"
        if dest.exists():
            p.error("Initialization artifact exists")
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": {
                    "mean": torch.as_tensor(mean).float(),
                    "std": torch.as_tensor(std).float(),
                }
            },
            dest,
        )
        dest.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    statistics_only=True,
                    not_pretrained_connector=True,
                    mean_sha256=sha(a.mean),
                    std_sha256=sha(a.std),
                ),
                indent=2,
            )
        )
    elif a.stage == "sources":
        rows = json.loads(a.records.read_text())
        test = {
            n.lstrip("M")
            for n in resolve_path("data", "HumanML3D/test.txt").read_text().split()
        }
        families = {split: set() for split in ["train", "val"]}
        out = []
        pairs = set()
        dest = root / "research_v158_source_residual/teacher_train_pairs/manifest.json"
        if dest.exists():
            p.error("Source manifest exists")
        for i, row in enumerate(rows):
            if not all(
                k in row for k in ["backend", "name", "text", "tokens", "split", "path"]
            ):
                p.error(f"Missing source fields: {i}")
            if (
                row["backend"] not in ["motiongpt3", "motionhiflow", "salad"]
                or row["split"] not in families
            ):
                p.error("Unknown provider or split")
            family = row["name"].lstrip("M")
            pair = (row["backend"], family)
            if pair in pairs:
                p.error("Duplicate provider/family record")
            pairs.add(pair)
            if family in test:
                p.error("Test family in training sources")
            families[row["split"]].add(family)
            path = Path(row["path"]).expanduser().resolve()
            x = np.load(path)
            if (
                x.shape != (112, 263)
                or x.dtype != np.float32
                or not np.isfinite(x).all()
            ):
                p.error(f"Expected finite float32 [112,263]: {path}")
            out.append(dict(row, path=str(path), SHA256=sha(path)))
        if families["train"] & families["val"]:
            p.error("Canonical family overlap")
        for provider in ["motiongpt3", "motionhiflow", "salad"]:
            if any(
                sum(r["backend"] == provider and r["split"] == s for r in out) != n
                for s, n in [("train", 256), ("val", 32)]
            ):
                p.error("Recorded recipe requires 256/32 sources per provider")
        if len(families["train"]) != 256 or len(families["val"]) != 32:
            p.error("Providers must share 256/32 families")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"records": out}, indent=2))
    else:
        dest = root / "research_v200_fd_domain/capture_manifest.json"
        if dest.exists():
            p.error("Capture manifest exists")
        rows = []
        for provider in ["motiongpt3", "motionhiflow", "salad"]:
            records = json.loads(
                (dest.parent / "capture" / provider / "manifest.json").read_text()
            )
            if len(records) != 288:
                p.error("Expected 288 capture records per provider")
            for row in records:
                if sha(dest.parent / row["raw_path"]) != row["raw_SHA256"]:
                    p.error("Capture hash mismatch")
            rows.extend(records)
        dest.write_text(json.dumps({"records": rows}, indent=2))
    print("Prepared", a.stage)


if __name__ == "__main__":
    main()
